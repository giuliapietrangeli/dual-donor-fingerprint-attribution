"""Frozen closed-set benchmark: eight geometry/neural combinations on Ferrara v2.

Validation selects weights/family; donor-disjoint out-of-fold logistic fusion.
Test is read only after selections are written. --run required for the long job.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
import random
import shutil
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).parent))
import ferrara_inference as transfer
from rank_fusion import ordered_ranks

OUT=ROOT/'outputs/ferrara_network_closed_set_v1'
NIGHT=ROOT/'outputs/networks/ferrara_v2_continuation'
GEN={"validation":ROOT/'outputs/generation/ferrara_train_validation_v2/validation',
     "test":ROOT/'outputs/generation/ferrara_test_fvc2002_v2'}
BASE={"validation":ROOT/"outputs/validation_a_v1", "test":ROOT/'outputs/final_test_v1/nbis'}
GEOMETRY=("NBIS globale","NBIS regionale","MCC globale","MCC regionale")
NEURAL=("DualeOverlap","Frammenti")
FAMILIES=("RRF","Borda","Z-score","Min-max","Selettiva","Logistica")
GRID=dict(geometry_weights=[round(x/20,2) for x in range(20,-1,-1)],
          selective_margins=[.05,.1,.2,.3,.5],selective_neural_weights=[.1,.25,.5,.75],rrf_k=60,
          logistic=dict(C=1.,class_weight="balanced",max_iter=400,groups=5,seed=42))


def read(path):return transfer.read(path)


def freeze(path,value):
    value=json.loads(json.dumps(value))
    if path.exists() and read(path)!=value:raise ValueError(f"Protocol changed: {path}")
    transfer.write(path,value)


def rows(split):
    return [r for r in read(GEN[split]/"manifest.json") if r["status"]=="generated"]


def setup_geometry(split):
    transfer.BASE=BASE[split];transfer.SOURCE=GEN[split];transfer.OUT=OUT/"geometry"/split
    transfer.cv2.setNumThreads(1);transfer.mcc.setup(split)


def geometry_task(row):return transfer.native(row)


def geometry_validation(records):
    for name in ("native",): (OUT/"geometry/validation"/name).mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=4,initializer=setup_geometry,initargs=("validation",)) as pool:
        for start in range(0,len(records),16):
            list(pool.map(geometry_task,records[start:start+16]))
            print(f"Matcher validation: {min(start+16,len(records))}/{len(records)}",flush=True)


def ranks_array(scores,positive,tolerance):
    output=np.full(scores.shape,np.inf)
    for index,row in enumerate(scores):
        rank=ordered_ranks([(i,float(v)) for i,v in enumerate(row) if np.isfinite(v) and (not positive or v>0)],tolerance)
        for i,v in rank.items():output[index,i]=v
    return output


def metrics(scores,valid,targets,tolerance=1e-7):
    truth=scores[np.arange(len(targets)),targets]
    positions=((scores>=truth[:,None]-tolerance)&valid).sum(1)
    positions=np.where(valid[np.arange(len(targets)),targets],positions,np.inf)
    return dict(total=len(targets),ranks={str(k):int((positions<=k).sum()) for k in (1,3,5,10)},
                rank1_percent=100*int((positions<=1).sum())/len(targets))


def scaled(x,kind):
    available=np.isfinite(x).all(1)
    clean=np.where(available[:,None],x,0.)
    if kind=="Z-score":out=(clean-clean.mean(1,keepdims=True))/np.maximum(clean.std(1,keepdims=True),1e-8)
    else:out=(clean-clean.min(1,keepdims=True))/np.maximum(np.ptp(clean,axis=1,keepdims=True),1e-8)
    return out,available


def load(split,records,selection):
    ids=read(BASE[split]/"protocol.json")["fingers"]
    i,j=np.triu_indices(20,1)
    lookup={(ids[a],ids[b]):k for k,(a,b) in enumerate(zip(i,j))}
    matrices={name:[] for name in GEOMETRY+NEURAL}
    targets,donors=[],[]
    hashes={}
    for row in records:
        q=row["query_id"]
        native=(OUT/"geometry/validation/native"/(q+".npz") if split=="validation" else
                ROOT/'outputs/ferrara_transfer_v2/native'/(q+".npz"))
        with np.load(native) as z:n,m=z["nbis"],z["mcc"]
        for label,array in (("NBIS",n),("MCC",m)):
            g=array[0]
            matrices[label+" globale"].append(np.where(np.minimum(g[i],g[j])>0,g[i]+g[j],0))
            matrices[label+" regionale"].append(transfer.pair_scores(array[1:],i,j,True))
        for label in NEURAL:
            path=(ROOT/selection[label]["best_validation_folder"]/"validation_scores"/(q+".npz") if split=="validation" else
                  OUT/"test_inference/scores"/(q+".npz"))
            with np.load(path) as z:
                x=z["scores"] if split=="validation" else z["dual" if label=="DualeOverlap" else "fragments"]
            assert x.shape[-2:]==(2,20)
            if label=="Frammenti":assert n.shape[0]==1+2*len(x),q
            matrices[label].append(transfer.pair_scores(x,i,j))
            hashes[str(path.relative_to(ROOT))]=transfer.sha(path)
        pair=tuple(sorted((int(row["finger_a"]),int(row["finger_b"]))))
        targets.append(lookup[pair]);donors.append(pair)
        hashes[str(native.relative_to(ROOT))]=transfer.sha(native)
    return {k:np.asarray(v) for k,v in matrices.items()},np.asarray(targets),donors,ids,hashes


def ingredients(g,n):
    rg=ranks_array(g,True,1e-7);rn=ranks_array(n,False,1e-7)
    zg,ag=scaled(g,"Z-score");zn,an=scaled(n,"Z-score")
    mg,_=scaled(g,"Min-max");mn,_=scaled(n,"Min-max")
    return dict(g=g,n=n,rg=rg,rn=rn,zg=zg,zn=zn,mg=mg,mn=mn,an=an)


def apply(p,config):
    family=config["family"]
    if family in ("RRF","Borda","Z-score","Min-max"):
        w=config["geometry_weight"]
        if family=="RRF":a,b=1/(60+p["rg"]),1/(60+p["rn"])
        elif family=="Borda":a,b=np.maximum(0,(191-p["rg"])/190),np.maximum(0,(191-p["rn"])/190)
        elif family=="Z-score":a,b=p["zg"],p["zn"]
        else:a,b=p["mg"],p["mn"]
        valid=((p["g"]>0)&(w>0))|(np.isfinite(p["n"])&(w<1))
        return w*a+(1-w)*b,valid,1e-12 if family in ("RRF","Borda") else 1e-7
    if family=="Selettiva":
        top=np.sort(p["g"],axis=1)[:,-2:]
        margin=(top[:,1]-top[:,0])/np.maximum(np.abs(top[:,1]),1e-8)
        gate=(margin<=config["margin"])&p["an"]
        w=config["neural_weight"]
        scores=np.where(gate[:,None],(1-w)*p["zg"]+w*p["zn"],p["g"])
        valid=np.where(gate[:,None],np.isfinite(p["n"]),p["g"]>0)
        return scores,valid,1e-7
    features=log_features(p)
    scores=features@np.asarray(config["coefficients"])+config["intercept"]
    return scores,(p["g"]>0)|np.isfinite(p["n"]),1e-7


def log_features(p):
    return np.stack([p["zg"],p["zn"],(p["g"]>0).astype(float),
                     np.broadcast_to(p["an"][:,None],p["g"].shape).astype(float)],axis=-1)


def logistic(p,targets,donors,ids):
    order=list(ids);random.Random(42).shuffle(order)
    group={f:k//4 for k,f in enumerate(order)}
    keys=[tuple(sorted({group[a],group[b]})) for a,b in donors]
    features=log_features(p)
    truth=np.arange(190)[None,:]==targets[:,None]
    scores=np.full(truth.shape,np.nan);folds=[]
    for key in sorted(set(keys)):
        held=set(key)
        fit=np.array([not held.intersection(k) for k in keys])
        evaluate=np.array([k==key for k in keys])
        assert fit.any() and evaluate.any()
        clf=LogisticRegression(C=1.,class_weight="balanced",max_iter=400,random_state=42)
        clf.fit(features[fit].reshape(-1,4),truth[fit].ravel())
        assert clf.n_iter_.max()<400,'Regression did not converge'
        scores[evaluate]=clf.decision_function(features[evaluate].reshape(-1,4)).reshape(-1,190)
        folds.append(dict(held_groups=key,fit_queries=int(fit.sum()),evaluated_queries=int(evaluate.sum())))
    assert np.isfinite(scores).all()
    clf=LogisticRegression(C=1.,class_weight="balanced",max_iter=400,random_state=42)
    clf.fit(features.reshape(-1,4),truth.ravel())
    assert clf.n_iter_.max()<400
    config=dict(family="Logistica",coefficients=clf.coef_[0].tolist(),intercept=float(clf.intercept_[0]),
                validation="out-of-fold with both donor groups excluded from fitting queries",folds=folds)
    return config,metrics(scores,(p["g"]>0)|np.isfinite(p["n"]),targets)


def choose(matrices,targets,donors,ids):
    choices={}
    for geometry in GEOMETRY:
        for neural in NEURAL:
            print(f"Fusioni validation: {geometry} + {neural}",flush=True)
            p=ingredients(matrices[geometry],matrices[neural]);families={};grid=[]
            for family in FAMILIES[:-1]:
                configs=([dict(family=family,geometry_weight=w) for w in GRID["geometry_weights"]] if family!="Selettiva" else
                         [dict(family=family,margin=t,neural_weight=w) for t in GRID["selective_margins"] for w in GRID["selective_neural_weights"]])
                for config in configs:
                    score,valid,tolerance=apply(p,config)
                    entry=dict(config=config,validation=metrics(score,valid,targets,tolerance))
                    grid.append(entry)
                    if family not in families or entry["validation"]["ranks"]["1"]>families[family]["validation"]["ranks"]["1"]:
                        families[family]=entry
            config,result=logistic(p,targets,donors,ids)
            families["Logistica"]=dict(config=config,validation=result)
            selected=max(families,key=lambda f:families[f]["validation"]["ranks"]["1"])
            choices[geometry+" + "+neural]=dict(geometry=geometry,neural=neural,selected_family=selected,
                                               families=families,grid=grid)
    return choices


def test_setup():
    transfer.BASE=BASE["test"];transfer.SOURCE=GEN["test"];transfer.OUT=OUT/"test_inference"
    transfer.cv2.setNumThreads(1);transfer.mcc.setup("test")


def collect_test(records,selection):
    # Reuse geometric calculations of the exact corrected generator; only neural weights change.
    for name in ("native","scores"):(OUT/"test_inference"/name).mkdir(parents=True,exist_ok=True)
    for row in records:
        source=ROOT/'outputs/ferrara_transfer_v2/native'/(row["query_id"]+".npz")
        dest=OUT/"test_inference/native"/source.name
        if not dest.exists():shutil.copy2(source,dest)
        assert transfer.sha(source)==transfer.sha(dest)
    transfer.BASE=BASE["test"];transfer.SOURCE=GEN["test"];transfer.OUT=OUT/"test_inference"
    transfer.worker_setup=test_setup
    transfer.collect_neural(records,NIGHT/"DualeOverlap/best.pt",NIGHT/"Frammenti/best.pt",False)


def baselines(matrices,targets):
    return {name:metrics(s,(s>0) if name in GEOMETRY else np.isfinite(s),targets,
                         1e-12 if name.startswith("NBIS") else 1e-7) for name,s in matrices.items()}


def finish(matrices,targets,choices):
    result={}
    for name,choice in choices.items():
        p=ingredients(matrices[choice["geometry"]],matrices[choice["neural"]])
        result[name]={}
        for family,entry in choice["families"].items():
            scores,valid,tolerance=apply(p,entry["config"])
            result[name][family]=metrics(scores,valid,targets,tolerance)
    return result


def report(choices,result):
    lines=['# Closed set: corrected Ferrara generator and retrained networks', "",
           'Validation-selected networks: DualeOverlap step12,000, Frammenti step17,000. No new training. Validation1,441 chimeras/79 failures; test1,489/31. Original60/20/20 finger split and scans1–4/5–8. Validation/test differ in fingers and case counts.', "",
           'Weights, techniques and regressions selected on validation before test inference. Logistic selection uses donor-group-held-out predictions; evaluated query donors do not appear in fitting queries of that fold. Final test model then fits full validation. Validation is observed development data, not an independent estimate; test was observed in previous experiments, so this is supplementary evaluation.', "",
           'Rank refers to unordered pairs of distinct fingers, not single donors. Higher is better. Ties treated conservatively. Zero-neural-weight fusion equals the geometric matcher and does not demonstrate neural contribution.', "",
           '## Standalone methods', "", '| Method | Validation rank1 | Test rank1 | Test rank3 | Test rank5 | Test rank10 |', '|---|---:|---:|---:|---:|---:|']
    for name in GEOMETRY+NEURAL:
        v=result["validation_baselines"][name];t=result["test_baselines"][name]
        cells=[f'{v["rank1_percent"]:.2f}%',*[f'{100*t["ranks"][str(k)]/t["total"]:.2f}%' for k in (1,3,5,10)]]
        lines.append('| '+name+" | "+" | ".join(cells)+" |")
    lines += ["", '## One validation-selected configuration per combination', "",
              '| Combination | Selected technique | Validation Rank1 | Test Rank1 | Test Rank3 | Test Rank5 | Test Rank10 |', '|---|---|---:|---:|---:|---:|---:|']
    for name,c in choices.items():
        f=c["selected_family"];entry=c["families"][f];t=result["test_fusions"][name][f]
        detail=f
        cfg=entry["config"]
        if "geometry_weight" in cfg:detail+=f' geometria {100*cfg["geometry_weight"]:g}%'
        if f=="Selettiva":detail+=f' margine {cfg["margin"]:g}, rete {100*cfg["neural_weight"]:g}%'
        cells=[detail,f'{entry["validation"]["rank1_percent"]:.2f}%',*[f'{100*t["ranks"][str(k)]/t["total"]:.2f}%' for k in (1,3,5,10)]]
        lines.append('| '+name+" | "+" | ".join(cells)+" |")
    lines += ["", '## By technique: weights selected exclusively on validation', "",
              'These are prespecified secondary comparisons; do not reselect a method using test.', "",
              '| Combination | Tecnica | Configurazione | Validation rank1 | Test rank1 |', '|---|---|---|---:|---:|']
    for name,c in choices.items():
        for family,entry in c["families"].items():
            config={k:v for k,v in entry["config"].items() if k not in ("family","folds","coefficients","intercept","validation")}
            t=result["test_fusions"][name][family]
            lines.append(f'| {name} | {family} | {json.dumps(config)} | {entry["validation"]["rank1_percent"]:.2f}% | {t["rank1_percent"]:.2f}% |')
    (OUT/"REPORT.md").write_text("\n".join(lines)+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--run",action="store_true");args=parser.parse_args()
    selection=read(NIGHT/"completed.json")
    for arm,step in (("DualeOverlap",12000),("Frammenti",17000)):
        state=torch.load(NIGHT/arm/"best.pt",map_location="cpu",weights_only=False)
        assert state["step"]==selection[arm]["best_step"]==step
        assert state["best"]==selection[arm]["best"]
    val=rows("validation");assert len(val)==1441
    print('Checks: best checkpoints12,000/17,000;8 combinations,6 techniques; no training.',flush=True)
    if not args.run:return
    OUT.mkdir(exist_ok=True)
    dependencies=[Path(__file__),Path(transfer.__file__),NIGHT/"completed.json",NIGHT/"DualeOverlap/best.pt",NIGHT/"Frammenti/best.pt",
                  GEN["validation"]/"manifest.json",GEN["test"]/"manifest.json",BASE["validation"]/"protocol.json",BASE["test"]/"protocol.json",
                  transfer.mcc.WHEEL,ROOT/'scripts/third_party/nbis/bin/mindtct',ROOT/'scripts/third_party/nbis/bin/bozorth3']
    dependencies += [ROOT/p for p in (
        'scripts/evaluation/mcc_matching.py', 'scripts/evaluation/pair_scoring.py',
        'scripts/generation/regional_hypotheses.py', 'scripts/classical/nbis_support.py',
        'scripts/networks/gallery_preprocessing.py', 'scripts/networks/identifier_factory.py',
        'scripts/networks/dual_donor_model.py', 'scripts/networks/dual_overlap.py', 'scripts/networks/training_support.py',
        'scripts/generation/fingerprint_preprocessing.py', 'scripts/fusion/rank_fusion.py')]
    for split in ("validation","test"):
        dependencies += [BASE[split]/"gallery"/f'ref_{r["finger"]}_{r["scan"]}.xyt'
                         for r in read(BASE[split]/"protocol.json")["gallery_records"]]
    freeze(OUT/'protocol.json',dict(grid=GRID,geometry=list(GEOMETRY),neural=list(NEURAL),families=list(FAMILIES),
         selection="max validation exact-pair rank1; first in declared family/grid order on ties; logistic OOF by donor groups",
         test="only after frozen validation choices; supplementary already observed test",
         hashes={str(p.relative_to(ROOT)):transfer.sha(p) for p in dependencies}))
    geometry_validation(val)
    matrices,targets,donors,ids,hashes=load("validation",val,selection)
    # Reproduce the checkpoint-selected validation counts before searching fusions.
    vb=baselines(matrices,targets)
    assert vb["DualeOverlap"]["ranks"]["1"]==480 and vb["Frammenti"]["ranks"]["1"]==437
    freeze(OUT/"hash_validation.json",hashes)
    choices_path=OUT/'validation_choices.json'
    if choices_path.exists():choices=read(choices_path)
    else:
        choices=choose(matrices,targets,donors,ids);freeze(choices_path,choices)
    freeze(OUT/"validation_choices_seal.json",dict(sha256=transfer.sha(choices_path)))
    print('Validation choices frozen. Starting test inference with the selected weights.',flush=True)
    test=rows("test");assert len(test)==1489
    collect_test(test,selection)
    tm,tt,td,ti,hashes=load("test",test,selection)
    freeze(OUT/"hash_test.json",hashes)
    result=dict(selection_hash=transfer.sha(choices_path),validation_baselines=vb,test_baselines=baselines(tm,tt),test_fusions=finish(tm,tt,choices))
    transfer.write(OUT/'results.json',result);report(choices,result)
    print(f"CLOSED SET COMPLETED: {OUT/'REPORT.md'}",flush=True)


if __name__=="__main__":main()
