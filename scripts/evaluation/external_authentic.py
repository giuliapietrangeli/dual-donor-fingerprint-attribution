"""Frozen external genuine-image diagnostics. Default prepares; --run executes."""
import argparse, csv, json, random, time, sys, hashlib
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2
from PIL import Image
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts'/s) for s in ('evaluation','networks','generation')]
import mcc_matching as mcc
import ferrara_training_v2 as t
from nbis_support import read_xyt, retain
import ferrara_inference as helper
OUT=ROOT/'outputs/external_authentic_v1'
DATABASES={'FVC2000_DB2_A':ROOT/'data/originals/FVC2000/Dbs/Db2_a','FVC2000_DB4_A':ROOT/'data/originals/FVC2000/Dbs/Db4_a'}
CK=ROOT/'outputs/networks/ferrara_v2_continuation/DualeOverlap/best.pt'
METHODS=['MCC globale','NBIS globale','DualeOverlap encoder globale (diagnostico)','DualeOverlap massimo teste (diagnostico)']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def write(p,x):helper.write(p,x)
def prepare():
 OUT.mkdir(exist_ok=True);dbs={};hashes={}
 for name,folder in DATABASES.items():
  rows=[]
  for p in sorted(folder.glob('*.tif')):
   finger,scan=map(int,p.stem.split('_'));assert 1<=finger<=100 and 1<=scan<=8
   with Image.open(p) as im:size=list(im.size);im.verify()
   h=sha(p);hashes[str(p.relative_to(ROOT))]=h;rows.append(dict(finger=finger,scan=scan,path=str(p.relative_to(ROOT)),sha256=h,size=size))
  assert len(rows)==800 and {(r['finger'],r['scan']) for r in rows}=={(f,s) for f in range(1,101) for s in range(1,9)}
  ids=list(range(1,101));random.Random(42).shuffle(ids);groups=[sorted(ids[k:k+20]) for k in range(0,100,20)]
  dbs[name]=dict(groups=groups,images=rows,kind='reale' if 'DB2' in name else 'sintetico')
  for sub in ('templates','scores'):(OUT/name/sub).mkdir(parents=True,exist_ok=True)
 deps=[Path(__file__),Path(mcc.__file__),mcc.WHEEL,Path(t.__file__),Path(t.dual.__file__),Path(t.base.__file__),CK]
 for p in deps:hashes[str(p.relative_to(ROOT))]=sha(p)
 protocol=dict(seed=42,databases=dbs,hashes=hashes,query_scans=[1,2,3,4],gallery_scans=[5,6,7,8],methods=METHODS,scope='External closed-set SINGLE-finger diagnosis on all genuine A images. No chimeras, training, weights/threshold tuning or pretrained networks.',gallery='five disjoint fixed groups20 fingers per database; max across four gallery scans per finger',physical_resolution='FVC2000 DB2 nominal500ppi, DB4 about500ppi; preserve native pixels for geometric matchers; PNG header500ppi rather than TIFF metadata1',resolution_source='https://www.eurasip.org/Proceedings/Eusipco/Eusipco2004/defevent/papers/cr1920.pdf',native_preprocessing='MINDTCT -m1, same retain(frame=True) as active pipeline; native geometry preserved',network='same frozen DualeOverlap12000; original reference preprocessing prepare(); global reference=True branch for single-finger diagnostic; optional maximum over the two heads, not pair decoding',selection='No dataset/group selection by accuracy. Original fingerprints unmodified. Group identities not known person-disjoint; cross-DB finger ID numbers do not establish shared identity.')
 t.freeze(OUT/'protocol.json',protocol);write(OUT/'preflight.json',dict(images=1600,readable=True,query_images_per_db=400,gallery_images_per_db=400,groups_per_db=5,training_updates=0,matching_started=False));return protocol

def extract(task):
 name,row=task;folder=OUT/name/'templates';dest=folder/f'{row["finger"]}_{row["scan"]}.xyt';meta=dest.with_suffix('.json')
 if dest.exists() and meta.exists():
  old=read(meta);assert old['source_sha256']==row['sha256'] and old['template_sha256']==sha(dest);return old
 cv2.setNumThreads(1);path=ROOT/row['path'];assert sha(path)==row['sha256']
 from tempfile import TemporaryDirectory
 with TemporaryDirectory(dir=folder) as tmp:
  p=Path(tmp);pixels=np.asarray(Image.open(path).convert('L'));Image.fromarray(pixels).save(p/'image.png',dpi=(500,500));helper.command([helper.BIN/'mindtct','-m1',p/'image.png',p/'raw'])
  points=retain(read_xyt(p/'raw.xyt'),pixels.shape[1],pixels.shape[0],frame=True);temp=dest.with_suffix('.tmp');temp.write_text(''.join(' '.join(map(str,x))+'\n' for x in points));temp.replace(dest)
 value=dict(source_sha256=row['sha256'],template_sha256=sha(dest),retained_minutiae=len(points));write(meta,value);return value

def geometric_group(task):
 name,index,group=task;dest=OUT/name/'scores'/f'group_{index}.npz'
 if dest.exists():return str(dest)
 cv2.setNumThreads(1)
 from types import ModuleType
 from zipfile import ZipFile
 mod=ModuleType('afis_mcc_pinned');sys.modules[mod.__name__]=mod
 with ZipFile(mcc.WHEEL) as wheel:exec(compile(wheel.read('afis/algorithms/mcc.py'),str(mcc.WHEEL),'exec'),mod.__dict__)
 mcc.matcher=mod;mcc.parameters=mod.MCCParams();base=OUT/name/'templates';refs=[base/f'{f}_{s}.xyt' for f in group for s in (5,6,7,8)];cyl=[mcc.cylinders(p) for p in refs];queries=[(f,s) for f in group for s in (1,2,3,4)]
 values=[];nbis=[]
 from tempfile import TemporaryDirectory
 with TemporaryDirectory(dir=OUT/name) as tmp:
  mates=Path(tmp)/'mates.txt'
  for f,s in queries:
   query=base/f'{f}_{s}.xyt';q=mcc.cylinders(query);values.append([mod.match_cylinder_sets(q,r,mcc.parameters).score for r in cyl]);mates.write_text(''.join(f'{query}\n{r}\n' for r in refs));native=np.fromstring(helper.command([helper.BIN/'bozorth3','-m1','-n','150','-A','minminutiae=10','-A','maxfiles=20000','-M',mates]),sep=' ');assert len(native)==80;nbis.append(native)
 temp=dest.with_suffix('.tmp')
 with temp.open('wb') as stream:np.savez_compressed(stream,mcc=np.asarray(values).reshape(80,20,4).max(-1),nbis=np.asarray(nbis).reshape(80,20,4).max(-1),fingers=np.asarray(group),queries=np.asarray(queries))
 temp.replace(dest);return str(dest)

def metric(scores,targets,positive):
 valid=scores>0 if positive else np.isfinite(scores);truth=scores[np.arange(len(scores)),targets];rank=((scores>=truth[:,None]-1e-7)&valid).sum(1);rank=np.where(valid[np.arange(len(scores)),targets],rank,np.inf)
 return dict(total=len(scores),ranks={str(k):int((rank<=k).sum()) for k in (1,3,5,10)},rank1_percent=float(100*(rank<=1).mean()))

@torch.inference_mode()
def run(protocol):
 start=time.monotonic()
 with ProcessPoolExecutor(max_workers=2) as pool:
  tasks=[(name,r) for name,db in protocol['databases'].items() for r in db['images']]
  for k,_ in enumerate(pool.map(extract,tasks),1):
   if k%100==0:print(f'Estrazione {k}/1600 | {(time.monotonic()-start)/60:.1f}min',flush=True)
  jobs=[(name,k+1,g) for name,db in protocol['databases'].items() for k,g in enumerate(db['groups'])]
  for k,path in enumerate(pool.map(geometric_group,jobs),1):print(f'Matching group {k}/10 completed: {path}',flush=True)
 device='mps' if torch.backends.mps.is_available() else 'cpu';torch.set_num_threads(4);cv2.setNumThreads(1);model=t.dual.Dual().eval().to(device);state=torch.load(CK,map_location='cpu',weights_only=False);assert state['step']==12000;model.load_state_dict(state['model']);del state
 results={}
 for name,db in protocol['databases'].items():
  cache=OUT/name/'embeddings.npz'
  if cache.exists():
   with np.load(cache) as z:glob=z['global'];heads=z['heads']
  else:
   glob=[];heads=[]
   for k in range(0,800,16):
    arrays=[]
    for r in db['images'][k:k+16]:
     raw=np.asarray(Image.open(ROOT/r['path']).convert('L'))
     try:a=t.base.prepare(raw)[0].astype('uint8')
     except ValueError:a=t.resize(raw)
     arrays.append(t.base.as_tensor(a))
    z=model.backbone(torch.stack(arrays).to(device));g=torch.nn.functional.normalize(model.project(z.mean((-1,-2))),dim=-1);att=model.attention(z).flatten(2).softmax(-1);e=torch.nn.functional.normalize(model.project(torch.einsum('bhn,bcn->bhc',att,z.flatten(2))),dim=-1);glob.append(g.cpu().numpy());heads.append(e.cpu().numpy())
   glob=np.concatenate(glob);heads=np.concatenate(heads);temp=cache.with_suffix('.tmp')
   with temp.open('wb') as stream:np.savez_compressed(stream,**{'global':glob,'heads':heads})
   temp.replace(cache)
  index={(r['finger'],r['scan']):k for k,r in enumerate(db['images'])};groups=[]
  for k,group in enumerate(db['groups'],1):
   with np.load(OUT/name/'scores'/f'group_{k}.npz') as z:geo=z['mcc'];nb=z['nbis'];queries=z['queries']
   qi=[index[tuple(q)] for q in queries];ri=[index[(f,s)] for f in group for s in (5,6,7,8)];target=np.asarray([group.index(int(f)) for f,s in queries]);gs=(glob[qi]@glob[ri].T).reshape(80,20,4).max(-1);hs=(heads[qi]@glob[ri].T).reshape(80,2,20,4).max((1,3))
   groups.append(dict(group=k,fingers=group,methods={m:metric(s,target,pos) for m,s,pos in zip(METHODS,[geo,nb,gs,hs],[True,True,False,False])}))
  overall={m:dict(total=400,ranks={str(k):sum(g['methods'][m]['ranks'][str(k)] for g in groups) for k in (1,3,5,10)}) for m in METHODS}
  results[name]=dict(groups=groups,overall=overall)
 write(OUT/'results.json',results)
 assert all(sha(ROOT/p)==h for p,h in protocol['hashes'].items())
 write(OUT/'final_integrity.json',dict(inputs_unchanged=True,no_training=True,no_chimeras=True,frozen_checkpoint_step=12000,seconds=time.monotonic()-start))
 lines=['# External authentic-image check','','Five disjoint20-finger groups per database,100 fingers total. Query1–4, gallery5–8, max over four references per finger.400 authentic queries per database. SINGLE-identity identification, not pair recovery. No training or adaptation.','', '| Database | Method | Rank1 ↑ | Rank3 ↑ | Rank5 ↑ |','|---|---|---:|---:|---:|']
 for name,x in results.items():
  for method,a in x['overall'].items():lines.append('| '+name+' | '+method+' | '+' | '.join(f'{a["ranks"][str(k)]}/400 ({100*a["ranks"][str(k)]/400:.2f}%)' for k in (1,3,5))+' |')
 lines+=['','## Interpretazione','','Global MCC/NBIS check authentic recognizability before generating chimeras. Regional search/pair fusion do not apply to single-donor authentic queries. Global network uses reference=True from the same checkpoint; max over heads is a separate diagnostic without the pair decoder. Do not call these chimera-recognition accuracies.','', 'DB2 real, DB4 synthetic: report separately, not as one population. Five disjoint galleries control cardinality, not five independent databases. Acquisitions/fingers are correlated; no independent binomial intervals. Do not choose groups or recalibrate matchers from outcomes. Later Ferrara generation must preserve groups/acquisitions;1,600 originals remain untouched.']
 (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines),flush=True)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');a=p.parse_args();protocol=prepare();print('Inventory/plan frozen:1,600 readable images, five groups per DB. No training.',flush=True)
 if a.run:run(protocol)
if __name__=='__main__':main()
