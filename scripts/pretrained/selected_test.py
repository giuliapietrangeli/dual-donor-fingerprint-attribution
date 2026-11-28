"""Frozen five-candidate closed-set test; separate model processes, no retraining."""
import argparse
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
import sys
from time import monotonic

import cv2
import numpy as np
from PIL import Image
import torch

import validation as common
import afr_validation as afr

ROOT=common.ROOT
OUT=ROOT/'outputs/pretrained_test_v1'
VAL=common.OUT
GEN=ROOT/'outputs/generation/ferrara_test_fvc2002_v2'
BASE=ROOT/'outputs/final_test_v1/nbis'
GEOMETRY=ROOT/'outputs/ferrara_transfer_v2/native'
MIXES=(("MCC globale","DMDpp"),("MCC regionale","DMDpp"),("MCC regionale","AFRNet"))


def frozen_selection():
    choices=common.read(VAL/"fusion_validation_choices.json")
    candidates={}
    for g,n in MIXES:
        name=g+" + "+n;c=choices[name];family=c["selected_family"]
        candidates[name]=dict(geometry=g,neural=n,family=family,
                             **c["families"][family])
    return candidates


def freeze(path,value):
    if path.exists() and common.read(path)!=value:raise ValueError(f"Configuration changed: {path}")
    common.write(path,value)


def freeze_before_test():
    OUT.mkdir(exist_ok=True)
    selection=frozen_selection()
    files=[Path(__file__),Path(common.__file__),Path(afr.__file__),VAL/"fusion_validation_choices.json",
           VAL/'DMDpp/protocol.json',VAL/'AFRNet/protocol.json',BASE/"protocol.json",GEN/"manifest.json"]
    freeze(OUT/'protocol.json',dict(candidates=selection,standalone=["DMDpp","AFRNet"],
        references=["MCC globale","MCC regionale"],policy="five candidates fixed on validation; no selection or tuning from test",
        scope="supplementary previously observed test; no training",
        hashes={str(p.relative_to(ROOT)):common.sha(p) for p in files}))
    return selection


def load_afr():
    sys.path[:0]=[str(common.EXTERNAL/"dependencies"),str(afr.SOURCE)]
    from other_models.AFRNet.AFRNet import AFRNet
    model=AFRNet(input_size=224,pretrained=False,num_classes=384,is_stn=True).eval()
    checkpoint=torch.load(afr.CHECKPOINT,map_location="cpu",weights_only=True)
    model.load_state_dict({k.removeprefix("module."):v for k,v in checkpoint["model"].items()},strict=True)
    del checkpoint
    device="mps" if torch.backends.mps.is_available() else "cpu";model.to(device)
    try:afr.encode(model,torch.zeros(1,3,224,224),device)
    except (RuntimeError,NotImplementedError):
        if device=="cpu":raise
        device="cpu";model.to(device)
    return model,device,afr.CHECKPOINT


def infer(name):
    freeze_before_test()
    torch.set_num_threads(4);cv2.setNumThreads(1)
    if name=="DMDpp":model,device,checkpoint,_=common.configure(name)
    else:model,device,checkpoint=load_afr()
    original=common.read(VAL/name/'protocol.json')
    for path,digest in original["hashes"].items():
        assert common.sha(ROOT/path)==digest,f"Dependency differs from validation: {path}"
    expected=(original["checkpoint_sha256"] if name=="DMDpp" else original["hashes"][str(checkpoint.relative_to(ROOT))])
    assert common.sha(checkpoint)==expected,'Weights differ from validation'
    folder=OUT/name
    for sub in ("scores","gallery_features","query_features"):(folder/sub).mkdir(parents=True,exist_ok=True)
    protocol=common.read(BASE/"protocol.json");gallery=protocol["gallery_records"];ids=protocol["fingers"]
    allowed={str((ROOT/g["path"]).resolve()) for g in gallery}
    def guard(event,args):
        if event=="open" and args and isinstance(args[0],(str,bytes)):
            p=str(args[0])
            if '/data/originals/' in p and str(Path(p).resolve()) not in allowed:
                raise PermissionError('Test: only original images from the frozen gallery')
    sys.addaudithook(guard)
    rows=[r for r in common.read(GEN/"manifest.json") if r["status"]=="generated"]
    assert len(rows)==1489 and len(gallery)==79
    columns=[[k for k,g in enumerate(gallery) if int(g["finger"])==f] for f in ids]
    freeze(folder/'protocol.json',dict(model=name,checkpoint_sha256=common.sha(checkpoint),validation_adapter_hash=common.sha(VAL/name/'protocol.json'),
        geometry_hashes={r["query_id"]:common.sha(GEOMETRY/(r["query_id"]+".npz")) for r in rows}))
    refs=[]
    for g in gallery:
        path=ROOT/g["path"];assert common.sha(path)==g["sha256"]
        with Image.open(path) as im:pixels=np.asarray(im.convert("L"))
        if name=="DMDpp":
            dest=folder/"gallery_features"/f'{g["finger"]}_{g["scan"]}.npz'
            if dest.exists():
                with np.load(dest) as z:ref={k:z[k] for k in z.files}
            else:
                mnt=common.read_xyt(BASE/"gallery"/f'ref_{g["finger"]}_{g["scan"]}.xyt')
                ref=common.describe(model,device,pixels,mnt);np.savez_compressed(dest,**ref)
            refs.append(ref)
        else:refs.append(afr.tensor(pixels))
    if name=="AFRNet":refs=afr.encode(model,torch.stack(refs),device)
    functions=common.dmd_functions() if name=="DMDpp" else None
    started=monotonic();done=0
    for number,row in enumerate(rows,1):
        q=row["query_id"];dest=folder/"scores"/(q+".npz")
        if dest.exists():continue
        source=GEN/row["image"];assert common.sha(source)==row["image_sha256"]
        with Image.open(source) as im:pixels=np.asarray(im.convert("L"))
        with np.load(GEOMETRY/(q+".npz")) as z:angles,offsets,center=z["angles"],z["offsets"],z["center"]
        if name=="DMDpp":
            path=folder/"query_features"/(q+".npz")
            if path.exists():
                with np.load(path) as z:query={k:z[k] for k in z.files}
            else:
                query=common.describe(model,device,pixels,common.points(source,pixels));np.savez_compressed(path,**query)
            mnt=query["mnt"];subsets=[np.arange(len(mnt))]
            for angle,offset in zip(angles,offsets):
                r=np.deg2rad(angle);side=(mnt[:,0]-center[0])*np.cos(r)+(mnt[:,1]-center[1])*np.sin(r)>=offset
                subsets.extend([np.flatnonzero(side),np.flatnonzero(~side)])
            scores=np.column_stack([common.dmd_match(functions,query,ref,subsets) for ref in refs])
        else:
            yy,xx=np.indices(pixels.shape);images=[afr.tensor(pixels)]
            for angle,offset in zip(angles,offsets):
                r=np.deg2rad(angle);side=(xx-center[0])*np.cos(r)+(yy-center[1])*np.sin(r)>=offset
                images.extend([afr.tensor(pixels,side),afr.tensor(pixels,~side)])
            features=afr.encode(model,torch.stack(images),device)
            scores=(features@refs.T).numpy()
        scores=np.column_stack([scores[:,col].max(1) for col in columns])
        assert scores.shape==(1+2*len(angles),20) and np.isfinite(scores).all()
        temporary=dest.with_suffix(".tmp")
        with temporary.open("wb") as stream:np.savez_compressed(stream,scores=scores)
        temporary.replace(dest)
        done+=1;elapsed=monotonic()-started
        print(f"{name} test {number}/{len(rows)} | {elapsed/60:.1f} min | residui indicativi {elapsed/done*(len(rows)-number)/60:.1f} min | {device}",flush=True)
    summary=common.evaluate_saved(folder,rows,ids);common.write(folder/'results.json',summary)
    print(f"TEST {name} COMPLETED",flush=True)


def benchmark_module():
    sys.path.insert(0,str(ROOT/'scripts/evaluation'))
    # The open-set legacy helpers also have a module named 'validation'.
    previous=sys.modules.pop("validation",None)
    try:
        import ferrara_network_fusion as benchmark
    finally:
        if previous is not None:sys.modules["validation"]=previous
    return benchmark


def summarize():
    benchmark=benchmark_module()
    choices=freeze_before_test()
    rows=benchmark.rows("test");ids=common.read(BASE/"protocol.json")["fingers"]
    i,j=np.triu_indices(20,1);lookup={(ids[a],ids[b]):k for k,(a,b) in enumerate(zip(i,j))}
    scores={name:[] for name in ("MCC globale","MCC regionale","DMDpp","AFRNet")};targets=[];hashes={}
    for name in ("DMDpp","AFRNet"):assert (OUT/name/'results.json').exists()
    for row in rows:
        q=row["query_id"];p=GEOMETRY/(q+".npz")
        with np.load(p) as z:m=z["mcc"]
        scores["MCC globale"].append(np.where(np.minimum(m[0,i],m[0,j])>0,m[0,i]+m[0,j],0))
        scores["MCC regionale"].append(common_pair(m[1:],i,j))
        for name in ("DMDpp","AFRNet"):
            path=OUT/name/"scores"/(q+".npz")
            with np.load(path) as z:x=z["scores"]
            assert x.shape==m.shape
            scores[name].append(common_pair(x[1:],i,j,False));hashes[str(path.relative_to(ROOT))]=common.sha(path)
        pair=tuple(sorted((int(row["finger_a"]),int(row["finger_b"]))))
        targets.append(lookup[pair])
    scores={k:np.asarray(v) for k,v in scores.items()};targets=np.asarray(targets)
    result={name:benchmark.metrics(x,x>0 if name.startswith("MCC") else np.isfinite(x),targets) for name,x in scores.items()}
    for name,c in choices.items():
        p=benchmark.ingredients(scores[c["geometry"]],scores[c["neural"]])
        s,v,t=benchmark.apply(p,c["config"]);result[name]=benchmark.metrics(s,v,targets,t)
    freeze(OUT/"hash_score_test.json",hashes);common.write(OUT/'results.json',result)
    baselines={name:common.read(VAL/name/'results.json')["regional_pair_ranks"]["1"]/1441*100 for name in ("DMDpp","AFRNet")}
    old=benchmark.read(benchmark.OUT/'results.json')
    lines=['# Pretrained models: five closed-set candidates on corrected Ferrara test', "",
        'Configurations chosen on validation before test. Two standalone networks, three fusions and cached global/regional MCC references. No new training or test-selected weights. Descriptor adaptations match validation. JIPNet excluded for computational cost, not accuracy.', "",
        '1,441 validation and1,489 test chimeras;79 and31 generation failures reported separately. Rank refers to unordered pairs of distinct fingers; higher is better. The test was previously observed: supplementary evaluation, not a new independent confirmation.', "",
        '| Method | Validation rank1 | Test rank1 | Test rank3 | Test rank5 | Test rank10 |', '|---|---:|---:|---:|---:|---:|']
    for name,t in result.items():
        v=(choices[name]["validation"]["rank1_percent"] if name in choices else baselines[name] if name in baselines else old["validation_baselines"][name]["rank1_percent"])
        cells=[f"{v:.2f}%"]+[f'{100*t["ranks"][str(k)]/t["total"]:.2f}%' for k in (1,3,5,10)]
        lines.append('| '+name+" | "+" | ".join(cells)+" |")
    lines += ["", 'Previous networks are not recomputed: regional MCC + our DualeOverlap remains a prior reference on the same generator/test,87.31% Rank-1. Do not select weights, models or candidates from this table.']
    (OUT/"REPORT.md").write_text("\n".join(lines)+"\n")
    print(f"FIVE CANDIDATES COMPLETED: {OUT/'REPORT.md'}",flush=True)


def common_pair(x,i,j,harmonic=True):
    result=np.zeros(len(i)) if harmonic else np.full(len(i),-np.inf)
    for a,b in x.reshape(-1,2,20):
        for u,v in ((i,j),(j,i)):
            score=np.divide(2*a[u]*b[v],a[u]+b[v],out=np.zeros(len(i)),where=a[u]+b[v]>0) if harmonic else a[u]+b[v]
            result=np.maximum(result,score)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--model",choices=("DMDpp","AFRNet"));p.add_argument("--summarize",action="store_true");p.add_argument("--check",action="store_true");a=p.parse_args()
    if a.check:
        c=frozen_selection();assert len(c)==3
        print('Checks passed: two standalone models, three fusions, techniques and weights already validation-selected. Test not started.')
    elif a.summarize:summarize()
    elif a.model:infer(a.model)
    else:p.error("Specificare --check, --model o --summarize")
