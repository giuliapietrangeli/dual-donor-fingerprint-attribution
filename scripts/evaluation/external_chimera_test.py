"""Frozen closed-set transfer on external corrected Ferrara chimeras; --run required."""
import argparse, json, sys, time, hashlib
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
from tempfile import TemporaryDirectory
from concurrent.futures import ProcessPoolExecutor, as_completed
from types import ModuleType
from zipfile import ZipFile
import cv2
import numpy as np
from PIL import Image
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts'/p) for p in ('evaluation','networks','generation')]
import ferrara_network_fusion as closed
import ferrara_training_v2 as t
from nbis_support import read_xyt, retain
from regional_hypotheses import hypotheses, CONFIG as GRID
SOURCE=ROOT/'outputs/generation/external_ferrara_v1'
AUTH=ROOT/'outputs/external_authentic_v1'
OUT=ROOT/'outputs/external_chimera_test_v1'
CK=closed.NIGHT/'DualeOverlap/best.pt'
METHODS=['MCC globale','MCC regionale','MCC regionale + DualeOverlap','DualeOverlap sola']
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):closed.transfer.write(p,x)
def folder(name,g):return OUT/name/f'group_{g}'
def source(name,g):return SOURCE/name/f'group_{g}'

def prepare():
 OUT.mkdir(exist_ok=True);auth=read(AUTH/'protocol.json');generation=read(SOURCE/'completed.json');genprotocol=read(SOURCE/'protocol.json');assert generation['attempts']==15200 and generation['frozen_inputs_unchanged'];assert genprotocol['groups']=={n:d['groups'] for n,d in auth['databases'].items()}
 # Verify unchanged source generator and checkpoint lineage without tuning or loading test labels for selection.
 for p,h in genprotocol['hashes'].items():assert sha(ROOT/p)==h,p
 assert auth['hashes'][str(CK.relative_to(ROOT))]==sha(CK)
 selection=read(closed.OUT/'validation_choices.json')['MCC regionale + DualeOverlap'];config=selection['families'][selection['selected_family']]['config'];assert config=={'family':'Z-score','geometry_weight':.55}
 deps=[Path(__file__),Path(closed.__file__),Path(closed.transfer.__file__),Path(closed.transfer.mcc.__file__),closed.transfer.mcc.WHEEL,Path(t.__file__),Path(t.dual.__file__),Path(t.base.__file__),Path(hypotheses.__code__.co_filename),AUTH/'protocol.json',SOURCE/'completed.json',SOURCE/'protocol.json',closed.OUT/'validation_choices.json',CK]
 plans={};images={}
 for name,db in auth['databases'].items():
  plans[name]={};deps.append(AUTH/name/'embeddings.npz')
  for gi,ids in enumerate(db['groups'],1):
   dest=folder(name,gi)
   for sub in ('native','scores'):(dest/sub).mkdir(parents=True,exist_ok=True)
   manifest=source(name,gi)/'manifest.json';deps.append(manifest);rows=read(manifest);assert len(rows)==1520 and len({r['query_id'] for r in rows})==1520
   assert {(int(r['finger_a']),int(r['finger_b']),int(r['scan'])) for r in rows}=={(a,b,s) for a in ids for b in ids if a!=b for s in (1,2,3,4)}
   generated=[r for r in rows if r['status']=='generated'];assert len(generated)==generation['summary'][name][str(gi)]['generated'];plans[name][str(gi)]=dict(ids=ids,attempts=1520,generated=len(generated),failures=1520-len(generated))
   for r in generated:images[str((source(name,gi)/r['image']).relative_to(ROOT))]=r['image_sha256']
   for f in ids:
    for s in (5,6,7,8):deps.append(AUTH/name/'templates'/f'{f}_{s}.xyt')
 hashes={str(p.relative_to(ROOT)):sha(p) for p in deps}
 protocol=dict(scope='Frozen external closed-set transfer, no training, test-domain selection or recalibration. Historical FVC2002 test not read for tuning.',methods=METHODS,primary_methods=METHODS[:3],neural_only='same computed embeddings, additional standalone diagnostic without extra inference',checkpoint_step=12000,fusion_config=config,groups=plans,matcher_grid=GRID,reference_policy='reuse native MINDTCT gallery templates and frozen global neural gallery embeddings from genuine control; four refs5..8 per finger',query_policy='native generated image for MINDTCT, retain(frame=True), same MCC implementation/params; neural resize max320 and centered pad, no augmentation',summary_policy='rank1/3/5/10 per group; per database pooled counts on all generated and unweighted mean across groups reported separately; generation failures separate, no replacement or recognition-dependent exclusions',hashes=hashes)
 closed.freeze(OUT/'protocol.json',protocol);closed.freeze(OUT/'image_hashes.json',images)
 write(OUT/'preflight.json',dict(generated_images=len(images),generation_attempts=15200,groups=10,checkpoint_lineage_verified=True,full_matching_started=False,no_training=True))
 return protocol

# Workers all use the same known pinned-module name, including for Numba cache compatibility.
def setup(name,gi):
 global NAME,GI,PARAMS,REFS,COLUMNS
 cv2.setNumThreads(1);NAME=name;GI=gi;group=read(AUTH/'protocol.json')['databases'][name]['groups'][gi-1]
 mod=ModuleType('afis_mcc_pinned');sys.modules[mod.__name__]=mod
 with ZipFile(closed.transfer.mcc.WHEEL) as wheel:exec(compile(wheel.read('afis/algorithms/mcc.py'),str(closed.transfer.mcc.WHEEL),'exec'),mod.__dict__)
 closed.transfer.mcc.matcher=mod;closed.transfer.mcc.parameters=mod.MCCParams();PARAMS=closed.transfer.mcc.parameters
 paths=[AUTH/name/'templates'/f'{f}_{s}.xyt' for f in group for s in (5,6,7,8)];REFS=[closed.transfer.mcc.cylinders(p) for p in paths];COLUMNS=[list(range(k*4,k*4+4)) for k in range(20)]

def native(row):
 dest=folder(NAME,GI)/'native'/(row['query_id']+'.npz')
 if dest.exists():
  with np.load(dest) as z:assert str(z['image_sha256'].item())==row['image_sha256'];assert z['mcc'].shape[-1]==20
  return row['query_id']
 path=source(NAME,GI)/row['image'];assert sha(path)==row['image_sha256'];pixels=np.asarray(Image.open(path).convert('L'));mcc=closed.transfer.mcc
 with TemporaryDirectory(dir=folder(NAME,GI)) as tmp:
  p=Path(tmp);closed.transfer.command([closed.transfer.BIN/'mindtct','-m1',path,p/'raw']);points=retain(read_xyt(p/'raw.xyt'),pixels.shape[1],pixels.shape[0],frame=True);cuts,fg=hypotheses(pixels,points);cuts=[c for c in cuts if c['eligible']];subsets=[points]+[points[idx] for cut in cuts for idx in cut['indices']];lookup={};scores=[]
  for subset in subsets:
   key=subset.tobytes()
   if key not in lookup:
    q=p/'query.xyt';q.write_text(''.join(' '.join(map(str,r))+'\n' for r in subset));c=mcc.cylinders(q);values=np.asarray([mcc.matcher.match_cylinder_sets(c,r,PARAMS).score for r in REFS]);lookup[key]=np.array([values[col].max() for col in COLUMNS])
   scores.append(lookup[key])
  result=dict(mcc=np.asarray(scores),angles=np.asarray([c['angle'] for c in cuts]),offsets=np.asarray([c['offset'] for c in cuts]),center=np.asarray(fg['center'] or [0,0]),shape=np.asarray(pixels.shape),image_sha256=np.asarray(row['image_sha256']))
 temp=dest.with_suffix('.tmp')
 with temp.open('wb') as stream:np.savez_compressed(stream,**result)
 temp.replace(dest);return row['query_id']

@torch.inference_mode()
def neural_group(name,gi,rows,protocol,model,device):
 db=read(AUTH/'protocol.json')['databases'][name];ids=db['groups'][gi-1];index={(r['finger'],r['scan']):k for k,r in enumerate(db['images'])}
 with np.load(AUTH/name/'embeddings.npz') as z:gallery=torch.from_numpy(z['global'][[index[f,s] for f in ids for s in (5,6,7,8)]])
 left,right=np.triu_indices(20,1);decisions=[]
 for start in range(0,len(rows),16):
  chunk=rows[start:start+16];pending=[r for r in chunk if not (folder(name,gi)/'scores'/(r['query_id']+'.npz')).exists()]
  if pending:
   tensors=[]
   for r in pending:
    path=source(name,gi)/r['image'];assert sha(path)==r['image_sha256'];pixels=t.resize(np.asarray(Image.open(path).convert('L')));tensors.append(t.base.as_tensor(pixels))
   emb,_=model(torch.stack(tensors).to(device));similarity=emb.cpu()@gallery.T;ds=similarity.reshape(len(pending),2,20,4).max(-1).values.numpy()
   for r,d in zip(pending,ds):
    dest=folder(name,gi)/'scores'/(r['query_id']+'.npz');tmp=dest.with_suffix('.tmp')
    with tmp.open('wb') as stream:np.savez_compressed(stream,dual=d[None],image_sha256=np.asarray(r['image_sha256']))
    tmp.replace(dest)
  for r in chunk:
   with np.load(folder(name,gi)/'native'/(r['query_id']+'.npz')) as z:matrix=z['mcc']
   with np.load(folder(name,gi)/'scores'/(r['query_id']+'.npz')) as z:assert str(z['image_sha256'].item())==r['image_sha256'];d=z['dual']
   g=matrix[0];globalpair=np.where(np.minimum(g[left],g[right])>0,g[left]+g[right],0)[None];regional=closed.transfer.pair_scores(matrix[1:],left,right,True)[None];neural=closed.transfer.pair_scores(d,left,right)[None];mix,valid,tol=closed.apply(closed.ingredients(regional,neural),protocol['fusion_config']);target=sorted([ids.index(int(r[k])) for k in ('finger_a','finger_b')]);ti=int(np.flatnonzero((left==target[0])&(right==target[1]))[0])
   values=[(globalpair,globalpair>0,1e-7),(regional,regional>0,1e-7),(mix,valid,tol),(neural,np.isfinite(neural),1e-7)]
   decisions.append(dict(query_id=r['query_id'],finger_a=int(r['finger_a']),finger_b=int(r['finger_b']),scan=int(r['scan']),metrics={n:closed.metrics(s,v,np.array([ti]),eps) for n,(s,v,eps) in zip(METHODS,values)}))
  if start%320==0:print(f'Network {name} group{gi}: {min(start+16,len(rows))}/{len(rows)}',flush=True)
 summary={m:dict(total=len(rows),ranks={str(k):sum(r['metrics'][m]['ranks'][str(k)] for r in decisions) for k in (1,3,5,10)}) for m in METHODS};write(folder(name,gi)/'decisioni.json',decisions);write(folder(name,gi)/'results.json',summary);return summary

def report(protocol):
 results={};lines=['# External closed-set transfer on Ferrara chimeras','','20-finger groups, checkpoint12000 and MCC0.55 Z-score fusion frozen from FVC2002. No external selection/calibration. Rank is the position of the unordered donor PAIR, not an individual finger. Generation failures separate.','', '| Database | Method | Pair Rank1 ↑ | Rank3 ↑ | Rank5 ↑ | Unweighted Rank1 mean over five groups ↑ |','|---|---|---:|---:|---:|---:|']
 for name,groups in protocol['groups'].items():
  rr={g:read(folder(name,int(g))/'results.json') for g in groups};total=sum(g['generated'] for g in groups.values());results[name]=dict(generation_attempts=7600,generated=total,generation_failures=7600-total,groups=rr,overall={})
  for m in METHODS:
   ranks={str(k):sum(r[m]['ranks'][str(k)] for r in rr.values()) for k in (1,3,5,10)};macro=float(np.mean([100*r[m]['ranks']['1']/r[m]['total'] for r in rr.values()]));results[name]['overall'][m]=dict(total=total,ranks=ranks,rank1_percent=100*ranks['1']/total,macro_group_rank1_percent=macro);cells=[f'{ranks[str(k)]}/{total} ({100*ranks[str(k)]/total:.2f}%)' for k in (1,3,5)];lines.append('| '+name+' | '+m+' | '+' | '.join(cells)+f' | {macro:.2f}% |')
 lines+=['','## Results by group','','| Database | Group | Generated/attempted | Method | Rank1 ↑ |','|---|---:|---:|---|---:|']
 for name,x in results.items():
  for g,ms in x['groups'].items():
   for m,a in ms.items():lines.append(f'| {name} | {g} | {a["total"]}/1520 | {m} | {100*a["ranks"]["1"]/a["total"]:.2f}% |')
 lines+=['','## Limiti','','Real/synthetic results are separate. Pooled results weight each generated chimera equally; mean group results weight each group equally and may differ with generation failures. Repeated pair scans/five galleries are not independent trials. Models remain frozen; these outcomes do not select new weights/thresholds.20-identity galleries match cardinality, not quality/difficulty. Standalone network uses the same inference as fusion, without extra training. No open set in this stage; caches preserve regional identity-aggregated minutiae scores and neural-head scores for later frozen open-set rules.']
 write(OUT/'results.json',results);(OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
 for p,h in protocol['hashes'].items():assert sha(ROOT/p)==h,p
 write(OUT/'completed.json',dict(frozen_inputs_unchanged=True,no_training=True,no_external_tuning=True,groups=10,generated_queries=sum(x['generated'] for x in results.values())));print('\n'.join(lines[:14]),flush=True)

def run(protocol):
 torch.set_num_threads(4);cv2.setNumThreads(1);device='mps' if torch.backends.mps.is_available() else 'cpu';model=t.dual.Dual().eval().to(device);state=torch.load(CK,map_location='cpu',weights_only=False);assert state['step']==12000;model.load_state_dict(state['model']);del state
 for name,groups in protocol['groups'].items():
  for g in groups:
   gi=int(g);rows=[r for r in read(source(name,gi)/'manifest.json') if r['status']=='generated'];pending=[r for r in rows if not (folder(name,gi)/'native'/(r['query_id']+'.npz')).exists()];start=time.monotonic()
   print(f'{name} group{g}/5: {len(rows)} chimeras, {len(pending)} new MCC cases, {len(rows)-len(pending)} in cache.',flush=True)
   if pending:
    pool=ProcessPoolExecutor(max_workers=2,initializer=setup,initargs=(name,gi))
    try:
     futures=[pool.submit(native,r) for r in pending]
     for done,f in enumerate(as_completed(futures),1):
      f.result()
      if done%10==0 or done==len(pending):
       elapsed=time.monotonic()-start;eta=elapsed/done*(len(pending)-done);print(f'MCC {name} group{g}: {done}/{len(pending)} new | elapsed {elapsed/60:.1f}min | GROUP remaining {eta/60:.1f}min',flush=True);write(OUT/'progress.json',dict(database=name,group=gi,completed_new=done,new_total=len(pending),group_elapsed_seconds=elapsed,group_estimated_remaining_seconds=eta))
    except BaseException:pool.shutdown(wait=False,cancel_futures=True);raise
    else:pool.shutdown(wait=True)
   neural_group(name,gi,rows,protocol,model,device)
 report(protocol)

def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');parser.add_argument('--smoke',action='store_true');a=parser.parse_args();protocol=prepare()
 if a.smoke:
  tests=[];start=time.monotonic()
  for name in protocol['groups']:
   gi=1;row=next(r for r in read(source(name,gi)/'manifest.json') if r['status']=='generated');setup(name,gi);native(row)
   with np.load(folder(name,gi)/'native'/(row['query_id']+'.npz')) as z:assert z['mcc'].shape[0]==1+2*len(z['angles']);assert z['mcc'].shape[1]==20;tests.append(dict(database=name,query_id=row['query_id'],regional_cuts=len(z['angles'])))
  write(OUT/'smoke.json',dict(cases=tests,seconds=time.monotonic()-start,no_training=True));print('Initial MCC matching passed on both databases.',flush=True)
 if a.run:run(protocol)
 else:print('Preparation completed. Full evaluation not run: use --run.',flush=True)
if __name__=='__main__':main()
