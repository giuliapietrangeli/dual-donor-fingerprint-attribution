"""Current Ferrara-v2 native and neural query inference support; no historical experiment runner."""
import hashlib, json, subprocess, sys
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
from tempfile import TemporaryDirectory
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
from PIL import Image
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts'/p) for p in ('networks','generation','fusion','classical')]
import mcc_matching as mcc
from gallery_preprocessing import intact_tensor
from identifier_factory import OUT as TRAIN, build_model
from dual_donor_model import Dual
from pair_scoring import pair_scores
from training_support import as_tensor
from regional_hypotheses import hypotheses
from nbis_support import read_xyt, retain
SOURCE=ROOT/'outputs/generation/ferrara_test_fvc2002_v2'
BASE=ROOT/'outputs/final_test_v1/nbis'
OUT=ROOT/'outputs/ferrara_transfer_v2'
BIN=ROOT/'scripts/third_party/nbis/bin'

def read(path):
    return json.loads(path.read_text())


def write(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n")
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def command(args):
    p=subprocess.run(list(map(str,args)),capture_output=True,text=True)
    if p.returncode:
        raise RuntimeError(p.stderr or p.stdout)
    return p.stdout


def worker_setup():
    cv2.setNumThreads(1)
    mcc.setup("test")


def native(row):
    """Compute matched scores with identical MINDTCT and region rules."""
    cache=OUT/"native"/(row["query_id"]+".npz")
    if cache.exists():
        with np.load(cache) as data:
            return {k:data[k] for k in data.files}
    source=SOURCE/row["image"]
    assert sha(source)==row["image_sha256"]
    with Image.open(source) as image:
        pixels=np.asarray(image.convert("L"))
    with TemporaryDirectory(dir=OUT) as directory:
        folder=Path(directory)
        image=folder/"input.png"
        Image.fromarray(pixels).save(image,dpi=(500,500))
        command([BIN/"mindtct","-m1",image,folder/"raw"])
        points=retain(read_xyt(folder/"raw.xyt"),pixels.shape[1],pixels.shape[0],frame=True)
        cuts,foreground=hypotheses(pixels,points)
        cuts=[cut for cut in cuts if cut["eligible"]]
        subsets=[points]+[points[idx] for cut in cuts for idx in cut["indices"]]
        lookup={};probes=[]
        for subset in subsets:
            key=subset.tobytes()
            if key not in lookup:
                path=folder/f"{len(lookup)}.xyt"
                path.write_text("".join(" ".join(map(str,x))+"\n" for x in subset))
                lookup[key]=path
            probes.append(lookup[key])
        paths=list(lookup.values())
        refs=[BASE/"gallery"/f'ref_{g["finger"]}_{g["scan"]}.xyt'
              for g in read(BASE/"protocol.json")["gallery_records"]]
        nbis={};matches={}
        for offset in range(0,len(paths),20):
            batch=paths[offset:offset+20]
            mates=folder/"mates.txt"
            mates.write_text("".join(f"{p}\n{g}\n" for p in batch for g in refs))
            scores=np.fromstring(command([BIN/"bozorth3","-m1","-n","150","-A","minminutiae=10",
                                           "-A","maxfiles=20000","-M",mates]),sep=" ",dtype=float)
            scores=scores.reshape(len(batch),len(refs))
            for path,s in zip(batch,scores):
                nbis[path]=np.array([s[col].max() for col in mcc.columns])
        for path in paths:
            cylinders=mcc.cylinders(path)
            s=np.array([mcc.matcher.match_cylinder_sets(cylinders,ref,mcc.parameters).score
                        for ref in mcc.refs])
            matches[path]=np.array([s[col].max() for col in mcc.columns])
        result=dict(nbis=np.array([nbis[p] for p in probes]),mcc=np.array([matches[p] for p in probes]),
                    angles=np.array([cut["angle"] for cut in cuts]),
                    offsets=np.array([cut["offset"] for cut in cuts]),
                    center=np.asarray(foreground["center"] or (0,0)),shape=np.array(pixels.shape))
    temporary=cache.with_suffix(".tmp")
    with temporary.open("wb") as stream:np.savez_compressed(stream,**result)
    temporary.replace(cache)
    return result


@torch.inference_mode()
def collect_neural(rows,dual_path,fragment_path,check):
    device="mps" if torch.backends.mps.is_available() else "cpu"
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    dual=Dual().eval().to(device)
    fragment=build_model("Frammenti").eval().to(device)
    dual.load_state_dict(torch.load(dual_path,map_location="cpu",weights_only=False)["model"])
    fragment.load_state_dict(torch.load(fragment_path,map_location="cpu",weights_only=False)["model"])
    protocol=read(BASE/"protocol.json")
    gallery=protocol["gallery_records"];ids=protocol["fingers"]
    columns=[[i for i,g in enumerate(gallery) if int(g["finger"])==f] for f in ids]
    def encode(model,tensors):
        return torch.cat([model(batch.to(device),reference=True).cpu() for batch in tensors.split(16)])
    tensors=torch.stack([intact_tensor(g) for g in gallery])
    dr,fr=encode(dual,tensors),encode(fragment,tensors)
    def aggregate(vectors,refs):
        scores=vectors.reshape(-1,vectors.shape[-1])@refs.T
        return torch.stack([scores[:,col].max(1).values for col in columns],dim=1).numpy()
    print(f"Inferenza su {device}; resuming from saved cases.",flush=True)
    with ProcessPoolExecutor(max_workers=4,initializer=worker_setup) as pool:
        for start in range(0,len(rows),8):
            batch=rows[start:start+8]
            pending={r["query_id"]:pool.submit(native,r) for r in batch
                     if not (OUT/"scores"/(r["query_id"]+".npz")).exists()}
            for row in batch:
                q=row["query_id"];dest=OUT/"scores"/(q+".npz")
                if dest.exists():continue
                geometry=pending[q].result()
                with Image.open(SOURCE/row["image"]) as im:
                    pixels=np.asarray(im.convert("L"))
                h,w=pixels.shape
                scale=320/max(h,w)
                pixels=cv2.resize(pixels,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
                embeddings,_=dual(as_tensor(pixels)[None].to(device))
                ds=aggregate(embeddings.cpu(),dr).reshape(1,2,20)
                y,x=np.indices(pixels.shape)
                cx,cy=geometry["center"]
                x=(x+.5)*w/pixels.shape[1]-.5-cx
                y=(y+.5)*h/pixels.shape[0]-.5-cy
                tiles=[]
                for angle,offset in zip(geometry["angles"],geometry["offsets"]):
                    angle=np.deg2rad(angle)
                    side=x*np.cos(angle)+y*np.sin(angle)>=offset
                    tiles.extend(as_tensor(np.where(mask,pixels,255)) for mask in (side,~side))
                fs=aggregate(encode(fragment,torch.stack(tiles)),fr).reshape(-1,2,20) if tiles else np.empty((0,2,20))
                temp=dest.with_suffix(".tmp")
                with temp.open("wb") as stream:
                    np.savez_compressed(stream,nbis=geometry["nbis"],mcc=geometry["mcc"],dual=ds,fragments=fs)
                temp.replace(dest)
            print(f"Completed {min(start+8,len(rows))}/{len(rows)} chimeras",flush=True)

