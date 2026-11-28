"""Frozen DMD++ / JIPNet regional adapters, validation only; no training/test.

Run one model per process because official repositories share a 'models' package.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
import torch
import yaml

ROOT=Path(__file__).resolve().parents[2]
EXTERNAL=ROOT/'scripts/third_party/pretrained'
OUT=ROOT/'outputs/pretrained_validation_v1'
GEN=ROOT/'outputs/generation/ferrara_train_validation_v2/validation'
BASE=ROOT/"outputs/validation_a_v1"
GEOMETRY=ROOT/'outputs/ferrara_network_closed_set_v1/geometry/validation/native'
sys.path.insert(0,str(ROOT/'scripts/classical'))
from nbis_support import read_xyt, retain


def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,x):
    p=path.with_suffix(".tmp");p.write_text(json.dumps(x,indent=2,allow_nan=False)+"\n");p.replace(path)


def configure(model_name):
    torch.set_num_threads(4);cv2.setNumThreads(1);torch.manual_seed(42)
    sys.path[:0]=[str(EXTERNAL/"dependencies"),str(EXTERNAL/("DMD" if model_name=="DMDpp" else "JIPNet"))]
    if model_name=="DMDpp":
        from models.model_zoo import DMD
        model=DMD(num_in=1,ndim_feat=6,pos_embed=True,input_norm=True,tar_shape=(128,128))
        checkpoint=EXTERNAL/"DMD/weights_DMDpp.pth"
        state=torch.load(checkpoint,map_location="cpu",weights_only=True)["model"]
        state={k.removeprefix("module."):v for k,v in state.items()}
        files=[EXTERNAL/"DMD/models"/name for name in ("model_zoo.py","resnet.py","inception.py","units.py")]
    else:
        from models.JIPNet import JIPNet
        cfg=yaml.safe_load((EXTERNAL/"JIPNet/ckpts/JIPNet/config.yaml").read_text())["model_cfg"]
        cfg.pop("model");cfg["input_size"]=160
        model=JIPNet(**cfg);checkpoint=EXTERNAL/"JIPNet/ckpts/JIPNet/best.pth"
        state=torch.load(checkpoint,map_location="cpu",weights_only=True)
        files=list((EXTERNAL/"JIPNet/models").rglob("*.py"))+[EXTERNAL/"JIPNet/ckpts/JIPNet/config.yaml"]
    model.load_state_dict(state,strict=True);model.eval()
    device="mps" if torch.backends.mps.is_available() else "cpu"
    try:
        model.to(device)
        size=128 if model_name=="DMDpp" else 160
        with torch.inference_mode():
            x=torch.zeros(1,1,size,size,device=device)
            result=model.get_embedding(x) if model_name=="DMDpp" else model([x,x])
            tensors=list(result.values()) if isinstance(result,dict) else result
            assert all(torch.isfinite(t).all() for t in tensors)
    except (RuntimeError,NotImplementedError) as error:
        if device=="cpu":raise
        print(f"MPS unavailable for {model_name}: {error}. Ripiego CPU.",flush=True)
        device="cpu";model.to(device)
    print(f"{model_name}: all weights loaded, device {device}, no training",flush=True)
    return model,device,checkpoint,files


def points(path,pixels):
    with TemporaryDirectory() as name:
        prefix=Path(name)/"raw"
        p=subprocess.run([str(ROOT/'scripts/third_party/nbis/bin/mindtct'),"-m1",str(path),str(prefix)],capture_output=True,text=True)
        if p.returncode:raise RuntimeError(p.stderr)
        return retain(read_xyt(prefix.with_suffix(".xyt")),pixels.shape[1],pixels.shape[0],frame=True)


def dmd_functions():
    """Use the official score and LSAR functions; replace only CUDA assignment by SciPy."""
    source=EXTERNAL/"DMD/evaluate_mnt.py"
    tree=ast.parse(source.read_text())
    wanted={"calculate_score_torchB","lsa_score_torchB","lsar_score_torchB"}
    code=ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in wanted],type_ignores=[])
    def assignment(cost):
        output=[]
        for matrix in cost.detach().cpu().numpy():
            rows,cols=linear_sum_assignment(matrix)
            a=np.full(matrix.shape[0],-1,np.int64);a[rows]=cols;assert (a>=0).all()
            output.append(a)
        return torch.as_tensor(np.asarray(output),device=cost.device)
    namespace=dict(torch=torch,batch_linear_assignment=assignment)
    exec(compile(code,str(source),"exec"),namespace)
    return namespace


@torch.inference_mode()
def describe(model,device,pixels,mnt):
    patches=[]
    yy,xx=np.indices((128,128),dtype=np.float32);xx-=64;yy-=64
    for x,y,theta,*_ in mnt:
        angle=np.deg2rad(2*theta)
        mx=x+np.cos(angle)*xx-np.sin(angle)*yy
        my=y+np.sin(angle)*xx+np.cos(angle)*yy
        patch=cv2.remap(pixels.astype(np.float32),mx.astype("float32"),my.astype("float32"),cv2.INTER_LINEAR,borderValue=127.5)
        patches.append(torch.from_numpy((patch.astype("float32")-127.5)/127.5)[None])
    if not patches:return dict(feature=np.empty((0,768),np.float32),mask=np.empty((0,64),np.float32),mnt=mnt[:,:3].astype(float))
    tensor=torch.stack(patches);features=[];masks=[]
    for chunk in tensor.split(16):
        result=model.get_embedding(chunk.to(device));features.append(result["feature"].cpu());masks.append(result["mask"].cpu())
    pose=mnt[:,:3].astype(float).copy();pose[:,2]*=2
    return dict(feature=torch.cat(features).numpy(),mask=torch.cat(masks).numpy(),mnt=pose)


def dmd_match(functions,query,gallery,subsets):
    if not len(query["mnt"]) or not len(gallery["mnt"]):return np.zeros(len(subsets))
    # Full local similarity matrix once per reference; regions reuse its corresponding rows.
    s=functions["calculate_score_torchB"](
        torch.from_numpy(query["feature"])[None],torch.from_numpy(gallery["feature"])[None],
        torch.from_numpy(query["mask"])[None],torch.from_numpy(gallery["mask"])[None],
        ndim_feat=12,Normalize=True,N_mean=5,binary=False,f2f_type=(0,0))
    result=[]
    for subset in subsets:
        if not len(subset):result.append(0.);continue
        score=functions["lsar_score_torchB"](s[:,subset],torch.tensor(query["mnt"][subset],dtype=torch.float32)[None],
                                              torch.tensor(gallery["mnt"],dtype=torch.float32)[None])
        value=float(score[0]);assert np.isfinite(value)
        result.append(value)
    return np.asarray(result)


def crop160(pixels,mask=None):
    foreground=pixels<245
    if mask is not None:foreground &= mask
    coords=np.argwhere(foreground)
    cy,cx=coords.mean(0) if len(coords) else np.array(pixels.shape)/2
    x0,y0=int(round(cx))-80,int(round(cy))-80
    out=np.full((160,160),255,np.uint8)
    x1,y1=max(0,x0),max(0,y0);x2,y2=min(pixels.shape[1],x0+160),min(pixels.shape[0],y0+160)
    image=pixels if mask is None else np.where(mask,pixels,255)
    if x2>x1 and y2>y1:out[y1-y0:y2-y0,x1-x0:x2-x0]=image[y1:y2,x1:x2]
    return torch.from_numpy((255.-out.astype("float32"))/255.)[None]


@torch.inference_mode()
def jip_encode(model,device,patches):
    return torch.cat([model.mid_layer(model.encoder(chunk.to(device))).cpu() for chunk in patches.split(16)])


@torch.inference_mode()
def jip_match(model,device,patches,references):
    # Every region is compared to all 80 native-resolution gallery center patches.
    # This is a declared crop adapter, not a reproduction of the paper's patch protocol.
    features=jip_encode(model,device,torch.stack(patches))
    result=np.empty((len(patches),len(references)),np.float32)
    for index,patch in enumerate(features):
        row=[]
        for start in range(0,len(references),16):
            ref=references[start:start+16].to(device)
            query=patch[None].expand(len(ref),-1,-1,-1).contiguous().to(device)
            logits,_=model.transformer_layer(query,ref)
            row.extend(torch.sigmoid(logits).cpu().reshape(-1).tolist())
        result[index]=row
    assert np.isfinite(result).all()
    return result


def evaluate_saved(folder,records,ids):
    i,j=np.triu_indices(20,1);counts={str(k):0 for k in (1,3,5,10)};global_counts=dict(counts)
    for row in records:
        with np.load(folder/"scores"/(row["query_id"]+".npz")) as z:matrix=z["scores"]
        a,b=matrix[1:].reshape(-1,2,20).transpose(1,0,2)
        values=np.maximum(a[:,i]+b[:,j],a[:,j]+b[:,i]).max(0) if len(a) else np.full(190,-np.inf)
        target=sorted((int(row["finger_a"]),int(row["finger_b"])))
        position=int(np.flatnonzero((np.array(ids)[i]==target[0])&(np.array(ids)[j]==target[1]))[0])
        scores_global=matrix[0,i]+matrix[0,j]
        for scores,out in ((values,counts),(scores_global,global_counts)):
            rank=int((scores>=scores[position]-1e-7).sum()) if np.isfinite(scores[position]) else 999
            for k in out:out[k]+=rank<=int(k)
    return dict(chimeras=len(records),regional_pair_ranks=counts,global_pair_ranks=global_counts)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",required=True,choices=("DMDpp",))
    parser.add_argument("--run",action="store_true")
    args=parser.parse_args()
    allowed={str((ROOT/g["path"]).resolve()) for g in read(BASE/"protocol.json")["gallery_records"]}
    def guard(event,args):
        if event=="open" and args and isinstance(args[0],(str,bytes)):
            p=str(args[0])
            if '/data/originals/' in p and str(Path(p).resolve()) not in allowed:
                raise PermissionError('Only original validation gallery images are authorized')
            if any(x in p for x in ('outputs/final_test_v1',"ferrara_test_fvc2002")):
                raise PermissionError('Test excluded from this stage')
    sys.addaudithook(guard)
    model,device,checkpoint,files=configure(args.model)
    if args.run and args.model=="JIPNet" and device!="mps":
        raise RuntimeError('Exhaustive JIPNet on CPU would be too slow. Run from the Mac Terminal with MPS available; no long computation has started.')
    folder=OUT/args.model
    for name in ("scores","gallery_features","query_features"):(folder/name).mkdir(parents=True,exist_ok=True)
    feature_version=sha(Path(__file__))[:12]
    gallery_cache=folder/"gallery_features"/feature_version;gallery_cache.mkdir(exist_ok=True)
    query_cache=folder/"query_features"/feature_version;query_cache.mkdir(exist_ok=True)
    protocol=read(BASE/"protocol.json");ids=protocol["fingers"];gallery=protocol["gallery_records"]
    if not args.run:
        gallery=[next(g for g in gallery if int(g["finger"])==f) for f in ids]
    columns=[[k for k,g in enumerate(gallery) if int(g["finger"])==f] for f in ids]
    records=[r for r in read(GEN/"manifest.json") if r["status"]=="generated"]
    assert len(records)==1441 and len(gallery)==(80 if args.run else 20)
    selected=records if args.run else records[:1]
    plan=dict(model=args.model,checkpoint_sha256=sha(checkpoint),validation_only=True,
        frozen=True,ppi=500,geometry="same cached eligible36 candidate cuts as NBIS/MCC; no source masks",
        dmd="official DMD++ descriptors and LSAR; scipy Hungarian replaces CUDA assignment; MINDTCT points; zero-deformation affine patches",
        jip="native160x160 foreground-centroid crop for each masked region and each reference; no rescaling; original pair model",
        aggregation="max reference score per finger; sum over opposite regions and donor assignments; max cuts",
        geometry_hashes={r["query_id"]:sha(GEOMETRY/(r["query_id"]+".npz")) for r in records},
        gallery_minutiae_hashes={f'{g["finger"]}_{g["scan"]}':sha(BASE/"gallery"/f'ref_{g["finger"]}_{g["scan"]}.xyt') for g in gallery},
        hashes={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),checkpoint,GEN/"manifest.json",BASE/"protocol.json",*files]})
    if args.run:
        path=folder/'protocol.json'
        if path.exists() and read(path)!=plan:raise ValueError('Code or inputs changed; do not mix caches')
        write(path,plan)
    functions=dmd_functions() if args.model=="DMDpp" else None
    refs=[]
    for g in gallery:
        path=ROOT/g["path"];assert sha(path)==g["sha256"]
        with Image.open(path) as im:pixels=np.asarray(im.convert("L"))
        if args.model=="DMDpp":
            dest=gallery_cache/f'{g["finger"]}_{g["scan"]}.npz'
            if dest.exists():
                with np.load(dest) as z:ref={k:z[k] for k in z.files}
            else:
                mnt=read_xyt(BASE/"gallery"/f'ref_{g["finger"]}_{g["scan"]}.xyt')
                ref=describe(model,device,pixels,mnt);np.savez_compressed(dest,**ref)
            refs.append(ref)
        else:refs.append(crop160(pixels))
    if args.model=="JIPNet":
        refs=jip_encode(model,device,torch.stack(refs))
    started=monotonic()
    for number,row in enumerate(selected,1):
        q=row["query_id"];dest=folder/"scores"/(q+".npz")
        if dest.exists() and args.run:continue
        source=GEN/row["image"];assert sha(source)==row["image_sha256"]
        with Image.open(source) as im:pixels=np.asarray(im.convert("L"))
        with np.load(GEOMETRY/(q+".npz")) as z:
            angles,offsets,center=z["angles"],z["offsets"],z["center"]
        if not args.run and args.model=="JIPNet":
            angles,offsets=angles[:1],offsets[:1]
        if args.model=="DMDpp":
            feat_path=query_cache/(q+".npz")
            if feat_path.exists():
                with np.load(feat_path) as z:query={k:z[k] for k in z.files}
            else:
                query=describe(model,device,pixels,points(source,pixels));np.savez_compressed(feat_path,**query)
            mnt=query["mnt"];subsets=[np.arange(len(mnt))]
            for angle,offset in zip(angles,offsets):
                r=np.deg2rad(angle);side=(mnt[:,0]-center[0])*np.cos(r)+(mnt[:,1]-center[1])*np.sin(r)>=offset
                subsets.extend([np.flatnonzero(side),np.flatnonzero(~side)])
            scores=np.column_stack([dmd_match(functions,query,ref,subsets) for ref in refs])
        else:
            yy,xx=np.indices(pixels.shape);patches=[crop160(pixels)]
            for angle,offset in zip(angles,offsets):
                r=np.deg2rad(angle);side=(xx-center[0])*np.cos(r)+(yy-center[1])*np.sin(r)>=offset
                patches.extend([crop160(pixels,side),crop160(pixels,~side)])
            scores=jip_match(model,device,patches,refs)
        scores=np.column_stack([scores[:,col].max(1) for col in columns])
        assert scores.shape==(1+2*len(angles),20) and np.isfinite(scores).all()
        if args.run:np.savez_compressed(dest,scores=scores)
        else:np.savez_compressed(folder/"preflight_scores.npz",scores=scores)
        elapsed=monotonic()-started
        remaining=elapsed/number*(len(selected)-number)
        print(f'{args.model}: {number}/{len(selected)} | {elapsed/60:.1f} min | estimated remaining {remaining/60:.1f} min | regioni {len(angles)}',flush=True)
    if args.run:
        summary=evaluate_saved(folder,records,ids);write(folder/'results.json',summary)
        print(summary,flush=True)
    else:
        write(folder/"preflight.json",dict(checkpoint_strict_load=True,finite_forward=True,
            device=device,real_query=selected[0]["query_id"],elapsed_seconds=monotonic()-started,
            training_updates=0,validation_complete=False))
        print('PREFLIGHT PASSED; full validation has not run.',flush=True)


if __name__=="__main__":main()
