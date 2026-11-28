"""Frozen AFR-Net reproduction as a cached descriptor adapter; validation only."""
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
from torch.nn import functional as F

import validation as common

ROOT=common.ROOT
OUT=common.OUT/"AFRNet"
SOURCE=common.EXTERNAL/"JIPNet"
CHECKPOINT=SOURCE/"ckpts/AFRNet/best.pth"


def tensor(pixels,mask=None):
    # Same native160 crop policy as the JIPNet adapter, but no grayscale inversion.
    patch=1-common.crop160(pixels,mask)
    padded=F.pad(patch,(32,32,32,32),value=1.)
    return (2*padded-1).repeat(3,1,1)


@torch.inference_mode()
def encode(model,images,device):
    result=[]
    for chunk in images.split(8):
        cnn,vit=model(chunk.to(device))
        result.append(torch.cat([np.sqrt(.2)*F.normalize(cnn,dim=-1),np.sqrt(.8)*F.normalize(vit,dim=-1)],dim=-1).cpu())
    output=torch.cat(result)
    assert output.shape[1]==768 and torch.isfinite(output).all()
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--run",action="store_true");args=parser.parse_args()
    torch.set_num_threads(4);cv2.setNumThreads(1);torch.manual_seed(42)
    sys.path[:0]=[str(common.EXTERNAL/"dependencies"),str(SOURCE)]
    from other_models.AFRNet.AFRNet import AFRNet
    model=AFRNet(input_size=224,pretrained=False,num_classes=384,is_stn=True).eval()
    checkpoint=torch.load(CHECKPOINT,map_location="cpu",weights_only=True)
    state={k.removeprefix("module."):v for k,v in checkpoint["model"].items()}
    model.load_state_dict(state,strict=True);del checkpoint,state
    device="mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device)
    try:
        encode(model,torch.zeros(1,3,224,224),device)
    except (RuntimeError,NotImplementedError) as error:
        if device=="cpu":raise
        print(f"MPS unavailable: {error}; ripiego CPU",flush=True)
        device="cpu";model.to(device)
    for name in ("scores",): (OUT/name).mkdir(parents=True,exist_ok=True)
    protocol=common.read(common.BASE/"protocol.json");gallery=protocol["gallery_records"];ids=protocol["fingers"]
    columns=[[k for k,g in enumerate(gallery) if int(g["finger"])==f] for f in ids]
    allowed={str((ROOT/g["path"]).resolve()) for g in gallery}
    def guard(event,args):
        if event=="open" and args and isinstance(args[0],(str,bytes)):
            p=str(args[0])
            if '/data/originals/' in p and str(Path(p).resolve()) not in allowed:raise PermissionError('Only validation gallery images allowed')
            if 'outputs/final_test_v1' in p or "ferrara_test_fvc2002" in p:raise PermissionError('Test excluded')
    sys.addaudithook(guard)
    rows=[r for r in common.read(common.GEN/"manifest.json") if r["status"]=="generated"]
    assert len(rows)==1441 and len(gallery)==80
    files=[Path(__file__),Path(common.__file__),CHECKPOINT,common.GEN/"manifest.json",common.BASE/"protocol.json",
           *list((SOURCE/"other_models/AFRNet").rglob("*.py"))]
    plan=dict(model="AFR-Net reproduction from JIPNet repository",frozen=True,validation_only=True,
        adapter="native160 centroid crops, white padding224, gray replicated3 channels, original normalization and internal STN; no RidgeNet or pairwise AlignNet",
        similarity="0.2 cosine CNN + 0.8 cosine ViT; encoder features computed once per region/reference",
        aggregation="max reference per identity; max over autonomous cuts and two side assignments",
        scope="adapter benchmark, not replication of published AFR-Net or JIPNet partial-fingerprint pipeline",
        geometry_hashes={r["query_id"]:common.sha(common.GEOMETRY/(r["query_id"]+".npz")) for r in rows},
        hashes={str(p.relative_to(ROOT)):common.sha(p) for p in files})
    if args.run:
        path=OUT/'protocol.json'
        if path.exists() and common.read(path)!=plan:raise ValueError('Protocol changed')
        common.write(path,plan)
    reference_images=[]
    for g in gallery:
        path=ROOT/g["path"];assert common.sha(path)==g["sha256"]
        with Image.open(path) as im:reference_images.append(tensor(np.asarray(im.convert("L"))))
    references=encode(model,torch.stack(reference_images),device)
    selected=rows if args.run else rows[:3]
    started=monotonic();done=0;times=[]
    for number,row in enumerate(selected,1):
        q=row["query_id"];dest=OUT/"scores"/(q+".npz")
        if args.run and dest.exists():continue
        source=common.GEN/row["image"];assert common.sha(source)==row["image_sha256"]
        with Image.open(source) as im:pixels=np.asarray(im.convert("L"))
        with np.load(common.GEOMETRY/(q+".npz")) as z:angles,offsets,center=z["angles"],z["offsets"],z["center"]
        yy,xx=np.indices(pixels.shape);images=[tensor(pixels)]
        for angle,offset in zip(angles,offsets):
            r=np.deg2rad(angle);side=(xx-center[0])*np.cos(r)+(yy-center[1])*np.sin(r)>=offset
            images.extend([tensor(pixels,side),tensor(pixels,~side)])
        t=monotonic();features=encode(model,torch.stack(images),device)
        scores=features@references.T
        scores=torch.stack([scores[:,c].max(1).values for c in columns],dim=1).numpy()
        assert scores.shape==(1+2*len(angles),20)
        if args.run:np.savez_compressed(dest,scores=scores)
        times.append(monotonic()-t);done+=1
        elapsed=monotonic()-started;remaining=elapsed/done*(len(selected)-number)
        print(f"AFRNet {number}/{len(selected)} | {elapsed/60:.1f} min | estimated remaining {remaining/60:.1f} min | {len(images)} viste | {device}",flush=True)
    if args.run:
        summary=common.evaluate_saved(OUT,rows,ids);common.write(OUT/'results.json',summary)
        print('AFR-Net validation completed',summary,flush=True)
    else:
        common.write(OUT/"preflight.json",dict(strict_checkpoint=True,finite_outputs=True,device=device,
            real_queries=3,all_80_gallery_references=True,seconds_per_query=times,
            estimated_full_validation_hours_same_device=float(np.mean(times)*1441/3600),training_updates=0))
        print('PREFLIGHT PASSED; no full validation or training started.',flush=True)


if __name__=="__main__":main()
