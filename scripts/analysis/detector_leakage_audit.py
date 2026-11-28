"""Read-only detector provenance / exact-duplicate audit, including derived controls."""
import csv, json, hashlib, sys, time, multiprocessing as mp
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
from PIL import Image
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts'/p) for p in ('detection','generation')]
import baseline_ml as b
import image_cnn as c
from generate_ferrara_train_validation import annotations
OUT=ROOT/'outputs/audit_leakage_rilevatore_v1'
SOURCES={'train':b.SOURCE/'train','validation':b.SOURCE/'validation','test':ROOT/'outputs/generation/ferrara_test_fvc2002_v2'}
def read(p):return b.read(p)
def sha(p):return b.sha(p)
def write(p,x):b.write(p,x)
def pixelhash(a):
 a=np.asarray(a);h=hashlib.sha256();h.update(str(a.shape).encode());h.update(str(a.dtype).encode());h.update(np.ascontiguousarray(a).tobytes());return h.hexdigest()
def setup():torch.set_num_threads(1);cv2.setNumThreads(1)
def derived(task):
 split,r=task;folder=SOURCES[split];path=folder/r['image'];assert sha(path)==r['image_sha256'];pixels=np.asarray(Image.open(path).convert('L'));a=b.image(r['source_a']);bb=b.image(r['source_b'])
 if split!='test':
  ap=folder/r['annotation'];assert sha(ap)==r['annotation_sha256']
  with np.load(ap) as z:region=z['region']
  # Independent check of provenance reconstruction for all stored annotations too.
  alpha,reconstructed_region=annotations(a,bb,pixels,r['generator_info']);np.testing.assert_array_equal(region,reconstructed_region)
 else:alpha,region=annotations(a,bb,pixels,r['generator_info'])
 common=region>0;aligned=cv2.warpAffine(bb,np.asarray(r['generator_info']['transform']),a.shape[::-1],borderValue=255);controls=[np.where(common,a,255).astype('uint8'),np.where(common,aligned,255).round().astype('uint8')];result=[]
 for kind,image in zip(['chimera','control_a','control_b'],[pixels]+controls):
  tensor,valid=c.preprocess(c.resize_pad(image));result.append(dict(split=split,query_id=r['query_id'],kind=kind,parents=sorted([int(r['finger_a']),int(r['finger_b'])]),raw_pixel_sha256=pixelhash(image),cnn_input_sha256=pixelhash(tensor.numpy().astype('float16')),foreground_valid=valid))
 return result

def duplicate_groups(rows,key,cross_only=True):
 groups=defaultdict(list)
 for r in rows:groups[r[key]].append(r)
 return [g for g in groups.values() if len(g)>1 and (not cross_only or len({r['split'] for r in g})>1)]

def main():
 start=time.monotonic();setup();OUT.mkdir(exist_ok=True)
 original=list(csv.DictReader((ROOT/'data/protocol_a_v1/images.csv').open()));by_path={r['path']:r for r in original};splits={s:sorted({int(r['finger']) for r in original if r['split']==s}) for s in SOURCES};assert [len(splits[s]) for s in SOURCES]==[60,20,20]
 assert all(not set(splits[a])&set(splits[b]) for a in SOURCES for b in SOURCES if a!=b)
 manifests={s:read(folder/'manifest.json') for s,folder in SOURCES.items()};generated={s:[r for r in rows if r['status']=='generated'] for s,rows in manifests.items()};assert [len(generated[s]) for s in SOURCES]==[13550,1441,1489]
 deps=[Path(__file__),ROOT/'data/protocol_a_v1/images.csv',b.OUT/'protocol.json',ROOT/'outputs/detector_nonlinear_ml_v1/protocol.json',c.OUT/'protocol.json',c.OUT/'sampling_plan.json',c.OUT/'completed.json',c.OUT/'best.pt',c.OUT/'initial_weights.pt',c.OUT/'best_validation.json',ROOT/'outputs/detector_test_v1/protocol.json']+[folder/'manifest.json' for folder in SOURCES.values()]
 before={str(p.relative_to(ROOT)):sha(p) for p in deps};write(OUT/'audit_protocol.json',dict(scope='Read-only source/model checks and recomputed exact hashes; no training, selection or modification of prior results.',hashes_before=before,notes='Exact duplicates only; no claim of perceptual/identity equivalence or person-disjointness. Recompute unaugmented network input hashes; augmented training checked via recipe provenance, not all augmented pixel realizations.'))
 original_rows=[];natural_rows=[]
 for r in original:
  path=ROOT/r['path'];assert sha(path)==r['sha256']
  with Image.open(path) as im:a=np.asarray(im.convert('L'))
  assert hashlib.sha256(str((a.shape[1],a.shape[0])).encode()+a.tobytes()).hexdigest()==r['pixel_sha256']
  row=dict(split=r['split'],path=r['path'],finger=int(r['finger']),scan=int(r['scan']),active=r['active'],pixel_sha256=pixelhash(a));original_rows.append(row)
  if r['active']=='1' and 1<=int(r['scan'])<=4:
   tensor,valid=c.preprocess(c.resize_pad(a));natural_rows.append(dict(split=r['split'],query_id='natural_'+r['finger']+'_'+r['scan'],kind='natural',parents=[int(r['finger'])],raw_pixel_sha256=pixelhash(a),cnn_input_sha256=pixelhash(tensor.numpy().astype('float16')),foreground_valid=valid))
 assert len(original_rows)==800 and len(natural_rows)==400
 # Every synthetic derivative depends on both sources, even mono-donor control pixels.
 for split,rows in manifests.items():
  for r in rows:
   assert r['split']==split and 1<=int(r['scan'])<=4 and int(r['finger_a'])!=int(r['finger_b'])
   for key,finger in [('source_a','finger_a'),('source_b','finger_b')]:
    src=by_path[r[key]];assert src['split']==split and src['finger']==str(r[finger]) and src['scan']==str(r['scan']) and src['active']=='1'
 # Reconstruct the exact mapping of CNN sampling indices to source records.
 data=c.Data();recipes=read(c.OUT/'sampling_plan.json');completed=read(c.OUT/'completed.json');steps=completed['steps'];assert steps==4000 and len(recipes)==4000
 uses=Counter();used_fingers=set()
 for batch in recipes[:steps]:
  assert len(batch)==24 and sum(s['label'] for s in batch)==12
  for s in batch:
   expected=1 if s['kind']=='chimera' else 0;assert s['label']==expected
   if s['kind']=='natural':
    r=data.natural['train'][s['index']];parents={int(r['finger'])};query='natural_'+r['finger']+'_'+r['scan']
   else:r=data.fusions['train'][s['index']];parents={int(r['finger_a']),int(r['finger_b'])};query=r['query_id']
   assert parents<=set(splits['train']) and not parents&set(splits['validation']+splits['test']);used_fingers|=parents;uses[query,s['kind']]+=1
 assert len(used_fingers)==60 and sum(uses.values())==96000
 write(OUT/'cnn_sampling.json',dict(actual_steps=steps,actual_views=96000,unique_base_images=len(uses),parents=sorted(used_fingers),views_by_type={k:sum(v for (q,kind),v in uses.items() if kind==k) for k in ['natural','chimera','control_a','control_b']},validation_or_test_training_views=0,gallery_scan_training_views=0))
 # ML cache metadata: all rows, parent/split/label must match original manifests.
 train_meta=[];cache_hash={}
 for split,rows in generated.items():
  if split=='test':continue
  for r in rows:
   path=b.OUT/'cache'/(r['query_id']+'.json');cache_hash[str(path.relative_to(ROOT))]=sha(path);value=read(path)['rows'];assert len(value)==3
   for row in value:
    assert row['split']==split and row['parents']==sorted([int(r['finger_a']),int(r['finger_b'])]);assert row['label']==int(row['kind']=='chimera');assert row['source_query_id']==r['query_id']
    if split=='train' and row['valid']:train_meta.append(row)
 for split in ['train','validation']:
  for r in data.natural[split]:
   path=b.OUT/'cache'/('natural_'+split+'_'+r['finger']+'_'+r['scan']+'.json');cache_hash[str(path.relative_to(ROOT))]=sha(path);rows=read(path)['rows'];assert len(rows)==1;row=rows[0];assert row['parents']==[int(r['finger'])] and row['split']==split and row['kind']=='natural' and row['label']==0
   if split=='train' and row['valid']:train_meta.append(row)
 cv_checks=[]
 for label,path in [('lineare',b.OUT/'training_cv_choice.json'),('nonlineare',ROOT/'outputs/detector_nonlinear_ml_v1/training_cv_choice.json')]:
  records=read(path);grids=records['grids'] if 'grids' in records else records['grid'];folds=read(b.OUT/'protocol.json')['folds']
  for feature,entries in grids.items():
   for entry in entries:
    for k,held in enumerate(folds):
     held=set(held);fit=[r for r in train_meta if not held.intersection(r['parents'])];ev=[r for r in train_meta if set(r['parents'])<=held];assert not {p for r in fit for p in r['parents']}&{p for r in ev for p in r['parents']};old=entry['folds'][k];assert old['fit_rows']==len(fit) and old['evaluation_rows']==len(ev) and old['crossing_excluded']==len(train_meta)-len(fit)-len(ev)
  cv_checks.append(dict(model=label,folds=3,parent_disjoint=True,stored_counts_match=True))
 # Frozen source/code chains and checkpoint selection, including validation-only thresholds.
 snapshots={}
 for name,path in [('lineare',b.OUT/'protocol.json'),('nonlineare',ROOT/'outputs/detector_nonlinear_ml_v1/protocol.json'),('CNN',c.OUT/'protocol.json'),('test',ROOT/'outputs/detector_test_v1/protocol.json')]:
  protocol=read(path)
  for rel,digest in protocol['hashes'].items():assert sha(ROOT/rel)==digest,rel
  snapshots[name]=dict(current_hashes_match=True)
 history=read(c.OUT/'history.json')['validation'];selected=max(history,key=lambda r:r['metrics']['detected']);bestval=read(c.OUT/'best_validation.json');assert selected['step']==completed['best_step']==bestval['step']==4000;assert selected['metrics']==bestval['metrics']
 state=torch.load(c.OUT/'best.pt',map_location='cpu',weights_only=False);assert state['protocol_hash']==sha(c.OUT/'protocol.json') and state['step']==4000;del state
 initial=torch.load(c.OUT/'initial_weights.pt',map_location='cpu',weights_only=False);model=c.Net();model.load_state_dict(initial);sig=c.signature(model);assert sig==read(c.OUT/'preflight.json')['initial_signature'];c.seed();fresh=c.Net();assert c.signature(fresh)==sig;del model,fresh,initial
 testproto=read(ROOT/'outputs/detector_test_v1/protocol.json');valmetrics={'ML lineare':read(b.OUT/'validation_results.json')['creste'],'Nonlinear ML':read(ROOT/'outputs/detector_nonlinear_ml_v1/validation_results.json')['creste'],'CNN':bestval['metrics']}
 for name,r in valmetrics.items():assert testproto['thresholds'][name]=={cap:p['threshold'] for cap,p in r['profiles'].items()}
 # Actual saved evaluation sample identities / labels equal the frozen test and val specs.
 for split,scorepath in [('validation',c.OUT/'best_validation_scores.npz'),('test',ROOT/'outputs/detector_test_v1/CNN_test.npz')]:
  expected={}
  for r in natural_rows:
   if r['split']==split:expected[r['query_id']]=(0,'natural')
  for r in generated[split]:
   for kind in ['chimera','control_a','control_b']:expected[r['query_id']+'_'+kind]=(int(kind=='chimera'),'chimera' if kind=='chimera' else 'processed')
  with np.load(scorepath) as z:
   assert len(z['sample_id'])==len(set(z['sample_id'].tolist()))==len(expected);actual={str(i):(int(y),str(k)) for i,y,k in zip(z['sample_id'],z['label'],z['kind'])};assert actual==expected
 # Hash every derived image at native pixels and at deterministic CNN base input.
 tasks=[(s,r) for s,rows in generated.items() for r in rows];derived_rows=[]
 pool=ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn'),initializer=setup)
 try:
  for n,result in enumerate(pool.map(derived,tasks,chunksize=4),1):
   derived_rows.extend(result)
   if n%1000==0:print(f'Audit pixel/provenienza {n}/{len(tasks)} fusioni | {(time.monotonic()-start)/60:.1f}min',flush=True)
 except BaseException:pool.shutdown(wait=False,cancel_futures=True);raise
 else:pool.shutdown(wait=True)
 allimages=natural_rows+derived_rows;assert len(allimages)==49840
 cross_raw=duplicate_groups(allimages,'raw_pixel_sha256');cross_cnn=duplicate_groups(allimages,'cnn_input_sha256');cross_original=duplicate_groups(original_rows,'pixel_sha256');within_original=duplicate_groups(original_rows,'pixel_sha256',False)
 write(OUT/'cross_split_duplicates.json',dict(originals=cross_original,all_derived_raw=cross_raw,cnn_base_inputs=cross_cnn));write(OUT/'all_original_duplicates.json',within_original)
 with (OUT/'image_hashes.csv').open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=['split','query_id','kind','parents','raw_pixel_sha256','cnn_input_sha256','foreground_valid']);writer.writeheader();writer.writerows({**r,'parents':','.join(map(str,r['parents']))} for r in allimages)
 assert all(sha(ROOT/p)==h for p,h in before.items());assert all(sha(ROOT/p)==h for p,h in cache_hash.items())
 results=dict(finger_splits=splits,source_metadata_valid=True,actual_CNN_training_views=96000,actual_CNN_test_or_validation_training_views=0,CV_checks=cv_checks,ML_cache_metadata_valid=True,hash_chains=snapshots,random_initialization_verified=True,checkpoint_selection_matches_validation=True,test_thresholds_match_validation=True,evaluation_IDs_labels_exact=True,images_reconstructed=len(allimages),cross_split_original_duplicate_groups=len(cross_original),cross_split_raw_duplicate_groups=len(cross_raw),cross_split_CNN_base_duplicate_groups=len(cross_cnn),original_duplicate_groups_including_within_split=len(within_original),inputs_unchanged=True,seconds=time.monotonic()-start)
 write(OUT/'results.json',results)
 lines=['# Detector leakage audit','','Read-only audit: no training, new threshold or result changes. Checks actual sample metadata, original/control pixels, base CNN inputs, ML caches, folds and checkpoints.','', '| Control | Esito |','|---|---|', '| Training/validation/test fingers | 60/20/20, disjoint sets |','| Samples actually consumed by CNN | 96,000 views, no validation/test parent |','| Monodonor controls | Both footprint/alignment parents remain in the split |','| Cache ML e CV | Metadata/etichette e conteggi dei fold coerenti, genitori disgiunti |','| Initial CNN weights | Match random seed42 initialization |','| Best CNN | Passo4000 coincide col criterio e la history validation |','| Test thresholds | Identical to saved validation thresholds for every model/profile |','| Validation/test IDs and labels | Exactly the expected samples; no substitution |',f'| Duplicati originals fra split | {len(cross_original)} groups |',f'| Raw image/control cross-split duplicates | {len(cross_raw)} groups |',f'| Duplicati input CNN base fra split | {len(cross_cnn)} groups |','| Source, weight and cache integrity | Hashes unchanged |']
 lines+=['',f'Reconstructed/checked49,840 images: originals, chimeras and two controls per chimera across all three splits.16,480 chimeras verified pixel-exactly; controls use the same parents/transforms. Duplicate groups among800 originals, including within-split groups: {len(within_original)}: details in JSON. Do not confuse these with cross-split leakage or actually consumed scans.','', '**Conclusione:** '+('no cross-split contamination detected by the implemented checks.' if not cross_original and not cross_raw and not cross_cnn else 'cross-split matches detected: inspect details before drawing leakage conclusions.'),'', '## Limiti che restano','','- Finger-disjoint, not certified person-disjoint: subject metadata are unavailable. All collection labels cannot be independently verified.','- Hashes detect exact duplicates, not perceptual similarity or mislabeled fingers. Similar ridge patterns across fingers alone do not demonstrate leakage.','- CNN inputs hashed before random augmentation. All96,000 training views checked for provenance/class through the consumed plan, not all regenerated to find post-augmentation collisions.','- Current snapshots/hashes are not independent immutable certification of history. Test appeared in other project tasks but was excluded from detector training.','- Generator artifacts and visual shortcuts are not sample leakage. Footprint controls do not eliminate all of them. This audit does not certify physical realism, transfer to other generators or identity recognition.','- Acquisitions and controls share fingers and are not statistically independent samples.','', 'Files: risultati.json, cnn_sampling.json, cross_split_duplicates.json, all_original_duplicates.json and image_hashes.csv.']
 (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines[:20]),flush=True)
if __name__=='__main__':main()
