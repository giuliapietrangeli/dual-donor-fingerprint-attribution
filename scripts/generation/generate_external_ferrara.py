"""User-launched external Ferrara-v2 generation within frozen twenty-finger groups."""
import argparse, json, time, sys, hashlib
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import cv2
from PIL import Image
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).parent))
import ferrara_image_v2 as generator
from generate_ferrara_train_validation import annotations
OUT=ROOT/'outputs/generation/external_ferrara_v1'
PARENT=ROOT/'outputs/external_authentic_v1/protocol.json'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):
 tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(p)
def freeze(p,x):
 x=json.loads(json.dumps(x))
 if p.exists():assert read(p)==x,f'Piano cambiato: {p}'
 else:write(p,x)
def prepare():
 parent=read(PARENT);OUT.mkdir(parents=True,exist_ok=True);plans=[];sources={}
 for name,db in parent['databases'].items():
  lookup={(r['finger'],r['scan']):r for r in db['images']}
  for group_id,group in enumerate(db['groups'],1):
   folder=OUT/name/f'group_{group_id}'
   for sub in ('images','annotations','cases'):(folder/sub).mkdir(parents=True,exist_ok=True)
   for scan in (1,2,3,4):
    for a in group:
     for b in group:
      if a==b:continue
      ra,rb=lookup[a,scan],lookup[b,scan]
      row=dict(database=name,group=group_id,query_id=f'{name}_g{group_id}_{a}_{b}_s{scan}',finger_a=a,finger_b=b,scan=scan,source_a=ra['path'],source_b=rb['path'],source_a_sha256=ra['sha256'],source_b_sha256=rb['sha256'])
      plans.append(row);sources[ra['path']]=ra['sha256'];sources[rb['path']]=rb['sha256']
 assert len(plans)==15200 and len(sources)==800
 for p,h in sources.items():assert sha(ROOT/p)==h,p
 deps=[Path(__file__),Path(generator.__file__),Path(generator.orientations.__code__.co_filename),Path(annotations.__code__.co_filename),PARENT]
 protocol=dict(generator_parameters=generator.PARAMETERS,parent_protocol_sha256=sha(PARENT),groups={n:d['groups'] for n,d in parent['databases'].items()},attempts=15200,attempts_per_database=7600,attempts_per_group=1520,source_scans=[1,2,3,4],gallery_scans_reserved=[5,6,7,8],plan_order='database/group/scan/ordered donor pair; all pairs within each group, no cross-group pairs',parameters_policy='same corrected Ferrara v2 as main project; no tuning for external data; native image pixels preserved; DB2 nominal500ppi, DB4 about500ppi',scope='generation only; no matching, model training, selection on recognition, or changes to frozen groups',failure_policy='All attempts recorded; ValueError generation failures separate. Unexpected exceptions stop for diagnosis, not silent failures. Empty pure donor regions also recorded as non-generated, no replacement.',hashes={str(p.relative_to(ROOT)):sha(p) for p in deps},source_hashes=sources)
 freeze(OUT/'protocol.json',protocol);freeze(OUT/'plan.json',plans)
 return plans,protocol

def worker(row):
 cv2.setNumThreads(1);folder=OUT/row['database']/f'group_{row["group"]}';record=folder/'cases'/(row['query_id']+'.json')
 if record.exists():
  result=read(record)
  if result['status']=='generated':
   assert sha(folder/result['image'])==result['image_sha256'];assert sha(folder/result['annotation'])==result['annotation_sha256']
  return result
 paths=[ROOT/row[k] for k in ('source_a','source_b')]
 for p,k in zip(paths,('source_a_sha256','source_b_sha256')):assert sha(p)==row[k]
 with Image.open(paths[0]) as im:a=np.asarray(im.convert('L'),np.float32)
 with Image.open(paths[1]) as im:b=np.asarray(im.convert('L'),np.float32)
 try:
  pixels,info=generator.generate(a,b);alpha,region=annotations(a,b,pixels,info)
 except ValueError as error:result=dict(row,status='generation_failed',reason=str(error))
 else:
  pure=[int((region==k).sum()) for k in (1,2)]
  if min(pure)==0:result=dict(row,status='no_pure_donor_region',reason='At least one donor has no pure region after blending',generator_info=info,pure_pixels=pure)
  else:
   dest=folder/'images'/(row['query_id']+'.png');tmp=dest.with_suffix('.tmp');Image.fromarray(pixels).save(tmp,format='PNG',dpi=(500,500));tmp.replace(dest)
   destann=folder/'annotations'/(row['query_id']+'.npz');tmp=destann.with_suffix('.tmp')
   with tmp.open('wb') as f:np.savez_compressed(f,alpha_a=alpha,region=region)
   tmp.replace(destann)
   result=dict(row,status='generated',image=str(dest.relative_to(folder)),annotation=str(destann.relative_to(folder)),image_sha256=sha(dest),annotation_sha256=sha(destann),generator_info=info,pure_pixels_a=pure[0],pure_pixels_b=pure[1])
 write(record,result);return result

def summarize(plans,protocol):
 stats={};allrows=[]
 for name,groups in protocol['groups'].items():
  stats[name]={}
  for group in range(1,6):
   folder=OUT/name/f'group_{group}';rows=[read(folder/'cases'/(r['query_id']+'.json')) for r in plans if r['database']==name and r['group']==group]
   assert len(rows)==1520;write(folder/'manifest.json',rows);allrows.extend(rows);stats[name][str(group)]=dict(attempts=1520,generated=sum(r['status']=='generated' for r in rows),failures=sum(r['status']!='generated' for r in rows))
 write(OUT/'manifest.json',allrows);write(OUT/'riepilogo.json',stats)
 lines=['# External chimeras: corrected Ferrara generator','','Complete planned generation, five disjoint20-finger groups per database, same authentic-control partition. Sources1–4; gallery5–8 reserved for later recognition. No matching or training.','', '| Database | Group | Attempts | Generated | Failures |','|---|---:|---:|---:|---:|']
 for name,groups in stats.items():
  for g,s in groups.items():lines.append(f'| {name} | {g} | {s["attempts"]} | {s["generated"]} | {s["failures"]} |')
 lines+=['','Chimeras use within-group fingers only, not all39,600 per-DB combinations followed by cross-group exclusion. Failures are neither replaced nor hidden. Later recognition must preserve groups/gallery/frozen parameters and report per-group and pooled generated-case results. Unweighted mean group percentages can differ from pooled ratios when success counts differ. Groups share domain/pipeline and are not five independent databases.']
 (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
 for p,h in {**protocol['hashes'],**protocol['source_hashes']}.items():assert sha(ROOT/p)==h,p
 write(OUT/'completed.json',dict(attempts=15200,summary=stats,frozen_inputs_unchanged=True,no_matching=True,no_training=True));print('\n'.join(lines),flush=True)

def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');parser.add_argument('--smoke',action='store_true');args=parser.parse_args();plans,protocol=prepare()
 if args.smoke:
  # Predetermined first planned case in each database; keep it for the full run.
  cases=[next(r for r in plans if r['database']==name) for name in protocol['groups']]
  start=time.monotonic();results=[worker(r) for r in cases];write(OUT/'preflight.json',dict(cases=[dict(query_id=r['query_id'],status=r['status']) for r in results],seconds=time.monotonic()-start,no_matching=True,no_training=True));print('Generation pilot:',[(r['query_id'],r['status']) for r in results],flush=True)
 if not args.run:print('Plan frozen:15,200 attempts. Use --run for the complete job.',flush=True);return
 start=time.monotonic();count=0;generated=0
 pool=ProcessPoolExecutor(max_workers=2)
 try:
  futures={pool.submit(worker,r):r for r in plans}
  for f in as_completed(futures):
   r=f.result();count+=1;generated+=int(r['status']=='generated')
   if count%20==0 or count==len(plans):
    elapsed=time.monotonic()-start;eta=elapsed/max(count,1)*(len(plans)-count);print(f'{count}/{len(plans)} | generated {generated} | elapsed {elapsed/60:.1f}min | estimated remaining {eta/60:.1f}min (variable cache and processing costs)',flush=True);write(OUT/'progress.json',dict(completed=count,total=len(plans),generated=generated,elapsed_seconds=elapsed,estimated_remaining_seconds=eta))
 except BaseException:
  pool.shutdown(wait=False,cancel_futures=True)
  raise
 else:pool.shutdown(wait=True)
 summarize(plans,protocol)
if __name__=='__main__':main()
