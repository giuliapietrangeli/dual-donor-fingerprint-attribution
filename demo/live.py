"""Fresh query inference against frozen gallery templates; no query-score cache."""
from functools import lru_cache
from tempfile import TemporaryDirectory
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[1]))
from repository_paths import Path
import threading, time
import numpy as np
from PIL import Image
import torch
import engine as m
T=m.closed.transfer
LOCK=threading.Lock()
@lru_cache(maxsize=1)
def gallery():
 T.cv2.setNumThreads(1);torch.set_num_threads(4);T.mcc.setup('test')
 device='mps' if torch.backends.mps.is_available() else 'cpu'
 dual=T.Dual().eval().to(device);fragment=T.build_model('Frammenti').eval().to(device)
 dual.load_state_dict(torch.load(m.closed.NIGHT/'DualeOverlap/best.pt',map_location='cpu',weights_only=False)['model'])
 fragment.load_state_dict(torch.load(m.closed.NIGHT/'Frammenti/best.pt',map_location='cpu',weights_only=False)['model'])
 proto=m.catalog()[1];images=torch.stack([T.intact_tensor(g) for g in proto['gallery_records']])
 def encode(model,tensors,reference=True):
  return torch.cat([model(b.to(device),reference=reference).cpu() for b in tensors.split(16)])
 return device,dual,fragment,encode(dual,images),encode(fragment,images),encode
@torch.inference_mode()
def compute(path):
 with LOCK:
  start=time.monotonic();device,dual,fragment,dr,fr,encode=gallery();warm=time.monotonic()
  with Image.open(path) as im:pixels=np.asarray(im.convert('L'))
  with TemporaryDirectory(dir=m.DEMO/'session') as directory:
   folder=Path(directory);source=folder/'input.png';Image.fromarray(pixels).save(source,dpi=(500,500))
   T.command([T.BIN/'mindtct','-m1',source,folder/'raw'])
   points=T.retain(T.read_xyt(folder/'raw.xyt'),pixels.shape[1],pixels.shape[0],frame=True)
   cuts,foreground=T.hypotheses(pixels,points);cuts=[c for c in cuts if c['eligible']]
   if not cuts:raise ValueError('No eligible regional separation was found in this image.')
   subsets=[points]+[points[idx] for c in cuts for idx in c['indices']];lookup={};scores=[]
   for subset in subsets:
    key=subset.tobytes()
    if key not in lookup:
     p=folder/f'{len(lookup)}.xyt';p.write_text(''.join(' '.join(map(str,x))+'\n' for x in subset));cyl=T.mcc.cylinders(p)
     s=np.array([T.mcc.matcher.match_cylinder_sets(cyl,r,T.mcc.parameters).score for r in T.mcc.refs]);lookup[key]=np.array([s[col].max() for col in T.mcc.columns])
    scores.append(lookup[key])
  geom=np.array(scores);h,w=pixels.shape;scale=320/max(h,w);resized=T.cv2.resize(pixels,(round(w*scale),round(h*scale)),interpolation=T.cv2.INTER_AREA)
  def aggregate(v,refs):
   s=v.reshape(-1,v.shape[-1])@refs.T
   return torch.stack([s[:,col].max(1).values for col in T.mcc.columns],dim=1).numpy()
  embeds,_=dual(T.as_tensor(resized)[None].to(device));ds=aggregate(embeds.cpu(),dr).reshape(1,2,20)
  yy,xx=np.indices(resized.shape);cx,cy=foreground['center'];xx=(xx+.5)*w/resized.shape[1]-.5-cx;yy=(yy+.5)*h/resized.shape[0]-.5-cy;tiles=[]
  for c in cuts:
   angle=np.deg2rad(c['angle']);side=xx*np.cos(angle)+yy*np.sin(angle)>=c['offset'];tiles.extend(T.as_tensor(np.where(mask,resized,255)) for mask in (side,~side))
  fs=aggregate(encode(fragment,torch.stack(tiles)),fr).reshape(-1,2,20)
  return (geom,ds,fs),dict(total_seconds=time.monotonic()-start,gallery_setup_seconds=warm-start,query_seconds=time.monotonic()-warm,device=device,eligible_cuts=len(cuts),gallery_templates_reused=True,query_scores_reused=False)
