"""User-launched from-scratch dual/fragment training on corrected Ferrara data.

No test evaluation, no matcher fusion, no optimizer updates without --train.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import json
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
import platform
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import cv2
import numpy as np
from PIL import Image
import torch
import torchvision
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/"scripts"/p) for p in ('generation', 'classical')]
import dual_overlap as dual
import training_support as base
from nbis_support import read_xyt, retain
from regional_hypotheses import hypotheses, CONFIG as CUT_CONFIG

SOURCE = ROOT/'outputs/generation/ferrara_train_validation_v2'
OUT = ROOT/'outputs/networks/ferrara_v2'
CONFIG = dict(seed=42, steps={"DualeOverlap":6000, "Frammenti":2000}, batch_chimeras=8,
              lr=1e-4, weight_decay=1e-4, temperature=.1, attention_weight=.1,
              overlap_weight=.5, reference_negatives=8, embedding=128,
              dual_validation_every=200, checkpoint_every=50,
              initialization="independent random seed42; no previous or pretrained weights",
              augmentation=base.CONFIG["augmentation"],
              preprocessing="composites resize aspect-preserving max320 then center-pad; original reference prepare() unchanged; masks nearest-neighbour",
              selection={"DualeOverlap":"highest validation exact-pair rank1; earliest tie",
                         "Frammenti":"fixed final step2000, as original fragment training"},
              fragment_validation="all eligible autonomous cuts; central-only diagnostic from same embeddings; no generation masks",
              scope="training and validation only; test and fusion excluded")


def read(path):
    return json.loads(path.read_text())


def freeze(path, value):
    value = json.loads(json.dumps(value))
    if path.exists() and read(path) != value:
        raise ValueError(f"Protocol changed: {path}; do not mix versions")
    base.jsonwrite(path, value)


def seed():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)


def resize(a):
    h,w = a.shape
    s = min(1.,320/max(h,w))
    return cv2.resize(a,(round(w*s),round(h*s)),interpolation=cv2.INTER_AREA) if s<1 else a.copy()


class Data:
    def __init__(self):
        self.hashes = {}
        self.manifest = read(SOURCE/"train/manifest.json")
        self.validation = [r for r in read(SOURCE/"validation/manifest.json") if r["status"]=="generated"]
        self.train_fingers = sorted({int(r["finger_a"]) for r in self.manifest})
        with (ROOT/'data/protocol_a_v1/images.csv').open() as stream:
            records = list(csv.DictReader(stream))
        allowed = {str((ROOT/r["path"]).resolve()) for r in records if r["split"] in ("train","validation") and r["active"]=="1"}
        def guard(event,args):
            if event == "open" and args and isinstance(args[0],(str,bytes)):
                p = str(args[0])
                if '/data/originals/' in p and str(Path(p).resolve()) not in allowed:
                    raise PermissionError('Test-image access blocked')
                if any(s in p for s in ('outputs/final_test_v1', "ferrara_test_fvc2002", "trasferimento_ferrara", 'ferrara_comparison_v2', "past projects")):
                    raise PermissionError('Test and archives excluded from training')
        sys.addaudithook(guard)
        train_ids = set(self.train_fingers)
        val_ids = {int(r["finger_a"]) for r in self.validation} | {int(r["finger_b"]) for r in self.validation}
        assert len(train_ids)==60 and len(val_ids)==20 and not train_ids & val_ids
        assert len(self.manifest)==14160 and len(self.validation)==1441
        self.originals,self.masks,self.gallery,self.val = {},{ },[],[]
        self.references = [r for r in records if r["split"] in ("train","validation") and r["active"]=="1" and 5<=int(r["scan"])<=8]
        assert len(self.references)==320
        for r in self.references:
            path = ROOT/r["path"]
            assert base.sha(path)==r["sha256"]
            self.hashes[r["path"]]=r["sha256"]
            with Image.open(path) as im:
                pixels = np.asarray(im.convert("L"))
            try:
                pixels,mask,_ = base.prepare(pixels)
            except ValueError:
                if r["split"]=="train":
                    raise
                pixels=resize(pixels); mask=pixels<255
            pixels=np.clip(pixels,0,255).astype("uint8")
            key=int(r["finger"]),int(r["scan"])
            if r["split"]=="train":
                self.originals[key]=pixels;self.masks[key]=mask
            else:
                self.gallery.append(dict(finger=key[0],scan=key[1],path=r["path"]))
                self.val.append(base.as_tensor(pixels))
        assert len(self.gallery)==80 and len(self.originals)==240
        for path in (SOURCE/'protocol.json', SOURCE/"train/manifest.json",SOURCE/"validation/manifest.json",
                     ROOT/'data/protocol_a_v1/images.csv', ROOT/'data/protocol_a_v1/gallery.csv'):
            self.hashes[str(path.relative_to(ROOT))]=base.sha(path)

    def verify_cases(self, full):
        for split, rows in (("train",self.manifest),("validation",self.validation)):
            successful=[r for r in rows if r["status"]=="generated"]
            for n,r in enumerate(successful if full else successful[:2],1):
                assert r["split"]==split and 1<=int(r["scan"])<=4
                assert int(r["finger_a"]) != int(r["finger_b"])
                for field in ("image","annotation"):
                    p=SOURCE/split/r[field]
                    assert base.sha(p)==r[field+"_sha256"],p
                if full and n%2000==0:
                    print(f"Integrity check {split}: {n}/{len(successful)}",flush=True)
        if full:
            for index,row in enumerate(self.manifest):
                if row["status"]=="generated":
                    self.case(index)  # Fail before any update if resizing removes a donor region.

    @lru_cache(maxsize=128)
    def case(self,index):
        row=self.manifest[index]
        with Image.open(SOURCE/"train"/row["image"]) as im:
            native=np.asarray(im.convert("L"))
        with np.load(SOURCE/"train"/row["annotation"]) as z:
            region=z["region"]
            pure=np.stack([region==1,region==2])
        assert pure.shape[1:]==native.shape
        pixels=resize(native)
        pure=np.stack([cv2.resize(m.astype("uint8"),pixels.shape[::-1],interpolation=cv2.INTER_NEAREST) for m in pure])
        assert all(m.any() for m in pure)
        return pixels,pure


def make_plan(data):
    # Preserve the old finger-balanced sampler and its fixed seed, on the new manifest.
    previous=dual.CONFIG["steps"]
    try:
        dual.CONFIG["steps"]=6000
        return dual.make_plan(data)
    finally:
        dual.CONFIG["steps"]=previous


def batch(data, recipe):
    images,masks,targets,refs=[],[],[],[]
    ids=[r["finger"] for r in recipe["references"]]
    for row in recipe["samples"]:
        pixels,pure=data.case(row["case_index"])
        augmented,mask=dual.augmented_chimera(pixels,pure,row["augmentation_seed"])
        images.append(base.as_tensor(augmented));masks.append(torch.from_numpy(mask.copy()))
        targets.append([ids.index(f) for f in row["donors"]])
    for ref in recipe["references"]:
        key=ref["finger"],ref["scan"]
        pixels,_=base.augment(data.originals[key],data.masks[key],ref["seed"])
        refs.append(base.as_tensor(pixels))
    return torch.stack(images),torch.stack(refs),torch.tensor(targets),torch.stack(masks)


def loss(model,tensors,arm):
    images,refs,targets,masks=tensors
    if arm=="Frammenti":
        pieces=torch.where(masks[:,:,None].bool(),images[:,None],1.)
        vectors=model(torch.cat([pieces.flatten(0,1),refs]),reference=True)
        scores=vectors[:2*len(images)].reshape(len(images),2,-1)@vectors[2*len(images):].T/.1
        return F.cross_entropy(scores.flatten(0,1),targets.flatten())
    features=model.backbone(torch.cat([images,refs]))
    query,reference=features[:len(images)],features[len(images):]
    logits=model.attention(query)
    weights=logits.flatten(2).softmax(-1)
    emb=F.normalize(model.project(torch.einsum("bhn,bcn->bhc",weights,query.flatten(2))),dim=-1)
    ref=F.normalize(model.project(reference.mean((-1,-2))),dim=-1)
    return dual.dual_loss(emb,logits,ref,targets,masks)


def prepare_cut(task):
    row,folder=task
    folder=Path(folder);dest=folder/(row["query_id"]+".json")
    if dest.exists():
        value=read(dest)
        assert value["image_sha256"]==row["image_sha256"]
        return value
    cv2.setNumThreads(1)
    source=SOURCE/"validation"/row["image"]
    assert base.sha(source)==row["image_sha256"]
    with Image.open(source) as im:
        pixels=np.asarray(im.convert("L"))
    with TemporaryDirectory(dir=folder) as name:
        prefix=Path(name)/"minutiae"
        result=subprocess.run([str(ROOT/'scripts/third_party/nbis/bin/mindtct'),"-m1",str(source),str(prefix)],capture_output=True,text=True)
        if result.returncode:
            raise RuntimeError(result.stderr)
        points=retain(read_xyt(prefix.with_suffix(".xyt")),pixels.shape[1],pixels.shape[0],frame=True)
    cuts,fg=hypotheses(pixels,points)
    value=dict(query_id=row["query_id"],image_sha256=row["image_sha256"],shape=list(pixels.shape),
               center=fg["center"],cuts=[dict(angle=c["angle"],offset=c["offset"]) for c in cuts if c["eligible"]])
    base.jsonwrite(dest,value)
    return value


def prepare_cuts(data):
    folder=OUT/"validation_cuts";folder.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for start in range(0,len(data.validation),32):
            list(pool.map(prepare_cut,((r,str(folder)) for r in data.validation[start:start+32])))
            if start%256==0:
                print(f"Regioni autonome validation: {min(start+32,len(data.validation))}/{len(data.validation)}",flush=True)


@torch.inference_mode()
def validate(model,data,device,arm,folder,step,save_scores=False):
    model.eval()
    ids=sorted({r["finger"] for r in data.gallery})
    columns=[[i for i,g in enumerate(data.gallery) if g["finger"]==f] for f in ids]
    references=torch.cat([model(torch.stack(data.val[i:i+16]).to(device),reference=True).cpu() for i in range(0,80,16)])
    left,right=np.triu_indices(20,1)
    rows=[]
    ranks={str(k):0 for k in (1,3,5,10)}
    central=dict(ranks)
    primitive=folder/"validation_scores";primitive.mkdir(exist_ok=True)
    def aggregate(emb):
        similarity=emb.cpu()@references.T
        return torch.stack([similarity[...,c].max(-1).values for c in columns],dim=-1).numpy()
    for start in range(0,len(data.validation),8):
        chunk=data.validation[start:start+8]
        if arm=="DualeOverlap":
            tensors=[]
            for r in chunk:
                with Image.open(SOURCE/"validation"/r["image"]) as im:
                    tensors.append(base.as_tensor(resize(np.asarray(im.convert("L")))))
            embeddings,_=model(torch.stack(tensors).to(device))
            matrices=[s[None] for s in aggregate(embeddings)]
            center_masks=[None]*len(chunk)
        else:
            matrices,center_masks=[],[]
            for r in chunk:
                cut=read(OUT/"validation_cuts"/(r["query_id"]+".json"))
                with Image.open(SOURCE/"validation"/r["image"]) as im:
                    native=np.asarray(im.convert("L"))
                pixels=resize(native);h,w=native.shape
                y,x=np.indices(pixels.shape)
                cx,cy=cut["center"] or (0,0)
                x=(x+.5)*w/pixels.shape[1]-.5-cx
                y=(y+.5)*h/pixels.shape[0]-.5-cy
                pieces=[]
                for c in cut["cuts"]:
                    angle=np.deg2rad(c["angle"])
                    side=x*np.cos(angle)+y*np.sin(angle)>=c["offset"]
                    pieces.extend(base.as_tensor(np.where(s,pixels,255)) for s in (side,~side))
                if pieces:
                    tensor=torch.stack(pieces)
                    emb=torch.cat([model(b.to(device),reference=True).cpu() for b in tensor.split(16)])
                    matrices.append(aggregate(emb).reshape(-1,2,20))
                else:
                    matrices.append(np.empty((0,2,20)))
                center_masks.append(np.array([c["offset"]==0 for c in cut["cuts"]],dtype=bool))
        for r,matrix,center_mask in zip(chunk,matrices,center_masks):
            target=sorted((int(r["finger_a"]),int(r["finger_b"])))
            target_index=int(np.flatnonzero((np.array(ids)[left]==target[0])&(np.array(ids)[right]==target[1]))[0])
            def pair_rank(values):
                if not len(values):return None
                a,b=values[:,0],values[:,1]
                scores=np.maximum(a[:,left]+b[:,right],a[:,right]+b[:,left]).max(0)
                return int(np.count_nonzero(scores>=scores[target_index]-1e-7))
            rank=pair_rank(matrix)
            for k in ranks:ranks[k]+=rank is not None and rank<=int(k)
            if center_mask is not None:
                center_rank=pair_rank(matrix[center_mask])
                for k in central:central[k]+=center_rank is not None and center_rank<=int(k)
            rows.append(dict(query_id=r["query_id"],targets=target,true_pair_rank=rank))
            # Keep full per-region identity scores for later fusion/open-set work.
            if save_scores or arm=="Frammenti" or step==CONFIG["steps"][arm]:
                np.savez_compressed(primitive/(r["query_id"]+".npz"),scores=matrix)
        if start%256==0:
            print(f"Validation {arm}: {min(start+8,len(data.validation))}/{len(data.validation)}",flush=True)
    summary=dict(total=len(rows),ranks=ranks,percent_rank1=100*ranks["1"]/len(rows),
                 generation_failures_separate=1520-len(rows),central_only_ranks=central if arm=="Frammenti" else None)
    base.jsonwrite(folder/f"validation_{step:04d}.json",dict(summary=summary,rows=rows))
    return summary


def preflight(data,plan):
    tensors=batch(data,plan[0]);again=batch(data,plan[0])
    assert all(torch.equal(a,b) for a,b in zip(tensors,again))
    # Two real augmented chimeras; no backward or optimizer update.
    tensors=(tensors[0][:2],tensors[1],tensors[2][:2],tensors[3][:2])
    values={}
    for arm in CONFIG["steps"]:
        seed();model=dual.Dual().eval()
        with torch.inference_mode():
            value=loss(model,tensors,arm)
            swap=loss(model,(tensors[0],tensors[1],tensors[2].flip(1),tensors[3].flip(1)),arm)
            assert torch.isfinite(value) and torch.allclose(value,swap,atol=1e-5)
            other=dual.Dual().eval();other.load_state_dict(model.state_dict())
            assert torch.equal(model(tensors[0],reference=True),other(tensors[0],reference=True))
        values[arm]=float(value)
        del model,other
    test=dual.pair_prediction(torch.tensor([[.9,.1,.0],[.0,.8,.1]]),[1,2,3])[0]
    assert test==[1,2]
    base.jsonwrite(OUT/"preflight.json",dict(zero_training_updates=True,losses=values,
        deterministic_inputs=True,permutation_invariant_loss=True,exact_weight_reload=True))
    print('Preflight passed: reproducible augmentation, finite permutation-invariant losses, reloadable weights. Zero updates.',flush=True)


def train(arm,data,plan,device,protocol_hash):
    folder=OUT/arm;folder.mkdir(exist_ok=True)
    if (folder/"completed.json").exists():
        assert read(folder/"completed.json")["protocol_hash"]==protocol_hash
        print(f"{arm} already completed",flush=True);return
    seed();model=dual.Dual().to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=CONFIG["lr"],weight_decay=CONFIG["weight_decay"])
    last=folder/"last.pt";start_step=0;best=-1;best_step=None;history=[];prior=0.
    if last.exists():
        state=torch.load(last,map_location=device,weights_only=False)
        assert state["protocol_hash"]==protocol_hash
        model.load_state_dict(state["model"]);optimizer.load_state_dict(state["optimizer"])
        start_step=state["step"];best=state["best"];best_step=state["best_step"]
        history=state["history"];prior=state["elapsed_seconds"]
        torch.set_rng_state(state["torch_rng"].cpu());random.setstate(state["python_rng"]);np.random.set_state(state["numpy_rng"])
        torch.mps.set_rng_state(state["mps_rng"].cpu())
    else:
        base.checkpoint(folder/"initial_weights.pt",model.state_dict())
    start=monotonic();target=CONFIG["steps"][arm]
    def state(step):
        return dict(model=model.state_dict(),optimizer=optimizer.state_dict(),step=step,best=best,best_step=best_step,
            history=history,elapsed_seconds=prior+monotonic()-start,protocol_hash=protocol_hash,
            torch_rng=torch.get_rng_state(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),mps_rng=torch.mps.get_rng_state())
    with (folder/"training.log").open("a",buffering=1) as log:
        def emit(s):
            print(s,flush=True);log.write(s+"\n")
        emit(f"{arm}: {start_step}/{target}; dispositivo {device}; initialization from scratch on the first run")
        for step in range(start_step+1,target+1):
            tensors=tuple(t.to(device) for t in batch(data,plan[step-1]))
            model.train();optimizer.zero_grad(set_to_none=True)
            value=loss(model,tensors,arm)
            if not torch.isfinite(value):raise RuntimeError('Non-finite loss')
            value.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),float("inf"),error_if_nonfinite=True);optimizer.step()
            history.append(dict(step=step,loss=float(value.detach().cpu())))
            evaluate=step==target or (arm=="DualeOverlap" and step%CONFIG["dual_validation_every"]==0)
            if evaluate:
                summary=validate(model,data,device,arm,folder,step)
                if summary["ranks"]["1"]>best:
                    best=summary["ranks"]["1"];best_step=step
                    base.checkpoint(folder/"best.pt",state(step))
                base.checkpoint(last,state(step))
                if step in (2000,4000,6000):base.checkpoint(folder/f"step{step:04d}.pt",state(step))
                emit(f"Validation {arm}: pair Rank1 {best}/{len(data.validation)} best at step {best_step}; attuale {summary['percent_rank1']:.2f}%")
            elif step%50==0:
                base.checkpoint(last,state(step))
            if step%50==0:
                elapsed=prior+monotonic()-start
                remaining=(monotonic()-start)/max(step-start_step,1)*(target-step)
                progress=dict(model=arm,step=step,total=target,loss_mean_last50=float(np.mean([h["loss"] for h in history[-50:]])),
                    elapsed_minutes=elapsed/60,remaining_model_minutes=remaining/60,best_correct=best,best_step=best_step)
                base.jsonwrite(folder/"progress.json",progress);base.jsonwrite(folder/"history.json",history)
                emit(f"{arm} {step}/{target} | loss {progress['loss_mean_last50']:.4f} | elapsed {elapsed/60:.1f} min | residui indicativi {remaining/60:.1f} min per questa rete")
        # Recompute primitive matrices from the selected checkpoint, not silently from last.
        selected=torch.load(folder/"best.pt",map_location=device,weights_only=False)
        model.load_state_dict(selected["model"])
        if selected["step"] == target:
            summary=read(folder/f"validation_{target:04d}.json")["summary"]
        else:
            summary=validate(model,data,device,arm,folder,selected["step"],save_scores=True)
        base.jsonwrite(folder/"validation_scores_metadata.json",dict(
            checkpoint="best.pt",step=selected["step"],ids=sorted({r["finger"] for r in data.gallery}),
            queries=len(data.validation),input="image pixels only; no generation annotations",
            sha256={r["query_id"]:base.sha(folder/"validation_scores"/(r["query_id"]+".npz")) for r in data.validation}))
        base.jsonwrite(folder/"completed.json",dict(steps=target,best_step=best_step,best_correct=best,
            total_validation=len(data.validation),summary=summary,protocol_hash=protocol_hash,
            selected_checkpoint="best.pt",primitive_scores_checkpoint_step=selected["step"]))
        emit(f"COMPLETED {arm}: {folder}")
    del model,optimizer
    torch.mps.empty_cache()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train",action="store_true")
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4);cv2.setNumThreads(1);seed()
    data=Data();data.verify_cases(full=args.train)
    plan=make_plan(data)
    assert len(plan)==6000
    for recipe in plan:
        for sample in recipe["samples"]:
            assert data.manifest[sample["case_index"]]["status"]=="generated"
            assert set(sample["donors"]) <= set(data.train_fingers)
    preflight(data,plan)
    if not args.train:
        print('Training not started. Run the .command launcher to train both networks.',flush=True);return
    if not torch.backends.mps.is_available():
        raise RuntimeError('Run from the Mac Terminal with MPS available')
    freeze(OUT/"sampling_plan.json",plan)
    paths=[Path(__file__),Path(dual.__file__),Path(base.__file__),ROOT/'scripts/networks/resnet_factory.py',
           ROOT/'scripts/generation/fingerprint_preprocessing.py',ROOT/'scripts/generation/regional_hypotheses.py',
           ROOT/'scripts/classical/nbis_support.py',ROOT/'scripts/third_party/nbis/bin/mindtct']
    hashes={**data.hashes,**{str(p.relative_to(ROOT)):base.sha(p) for p in paths}}
    protocol=dict(config=CONFIG,hashes=hashes,plan_hash=base.sha(OUT/"sampling_plan.json"),cut_config=CUT_CONFIG,
         versions=dict(python=platform.python_version(),torch=torch.__version__,torchvision=torchvision.__version__,numpy=np.__version__,opencv=cv2.__version__),
         validation_scoring="unordered distinct pair; conservative worst rank for ties; max over gallery scans5–8",
         reproducibility="seed and RNG state restored; no guarantee of bitwise identity across hardware/software")
    freeze(OUT/'protocol.json',protocol)
    print('Preparing autonomous validation regions; true masks are not used to choose cuts.',flush=True)
    prepare_cuts(data)
    for arm in CONFIG["steps"]:
        train(arm,data,plan,"mps",base.sha(OUT/'protocol.json'))
    base.jsonwrite(OUT/"completed.json",{arm:read(OUT/arm/"completed.json") for arm in CONFIG["steps"]})
    print('BOTH NETWORKS COMPLETED. Fusions and test not executed.',flush=True)


if __name__=="__main__":
    main()
