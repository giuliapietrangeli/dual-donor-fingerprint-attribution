"""Frozen detector test: CNN primary, fixed ML baselines, no fitting/calibration."""
import csv, json, pickle, os, time
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
from contextlib import nullcontext
import cv2
import numpy as np
from PIL import Image
import torch
from threadpoolctl import threadpool_limits
import image_cnn as c
import baseline_ml as b
import sys
ROOT=b.ROOT;OUT=ROOT/'outputs/detector_test_v1';SOURCE=ROOT/'outputs/generation/ferrara_test_fvc2002_v2'
sys.path.insert(0,str(ROOT/'scripts/generation'))
from generate_ferrara_train_validation import annotations
METHODS=['ML lineare','Nonlinear ML','CNN']

def read(p):return b.read(p)
def sha(p):return b.sha(p)
def write(p,x):b.write(p,x)
def task_work(task):
 cv2.setNumThreads(1)
 if task['kind']=='natural':
  r=task['row'];assert sha(ROOT/r['path'])==r['sha256'];items=[dict(sample_id='natural_'+r['finger']+'_'+r['scan'],kind='natural',label=0,pixels=b.image(r['path']).astype('uint8'))]
 else:
  r=task['row'];assert sha(SOURCE/r['image'])==r['image_sha256'];pixels=np.asarray(Image.open(SOURCE/r['image']).convert('L'));a=b.image(r['source_a']);bb=b.image(r['source_b']);_,region=annotations(a,bb,pixels,r['generator_info']);common=region>0;aligned=cv2.warpAffine(bb,np.asarray(r['generator_info']['transform']),a.shape[::-1],borderValue=255)
  items=[dict(sample_id=r['query_id']+'_chimera',kind='chimera',label=1,pixels=pixels),dict(sample_id=r['query_id']+'_control_a',kind='processed',label=0,pixels=np.where(common,a,255).astype('uint8')),dict(sample_id=r['query_id']+'_control_b',kind='processed',label=0,pixels=np.where(common,aligned,255).round().astype('uint8'))]
 result=[]
 for item in items:
  im=item.pop('pixels');f=b.extract(im);tensor,valid=c.preprocess(c.resize_pad(im));result.append(dict(item,ml_valid=f['valid'],features=f['features'],cnn_foreground_valid=valid,cnn=tensor.numpy().astype('float16')))
 return result

def main():
 started=time.monotonic();OUT.mkdir(exist_ok=True);torch.set_num_threads(1);cv2.setNumThreads(1);thread_limit=threadpool_limits(limits=1);device='cpu'
 completed=read(c.OUT/'completed.json');assert completed['best_step']==4000 and completed['no_test'];assert completed['protocol_hash']==sha(c.OUT/'protocol.json')
 valcnn=read(c.OUT/'best_validation.json');assert valcnn['step']==4000
 vals={'ML lineare':read(b.OUT/'validation_results.json')['creste'],'Nonlinear ML':read(ROOT/'outputs/detector_nonlinear_ml_v1/validation_results.json')['creste'],'CNN':valcnn['metrics']}
 thresholds={name:{cap:p['threshold'] for cap,p in r['profiles'].items()} for name,r in vals.items()}
 allrows=list(csv.DictReader((ROOT/'data/protocol_a_v1/images.csv').open()));natural=[r for r in allrows if r['split']=='test' and r['active']=='1' and 1<=int(r['scan'])<=4];trainval={int(r['finger']) for r in allrows if r['split'] in ('train','validation')};assert len(natural)==80 and not {int(r['finger']) for r in natural}&trainval
 manifest=read(SOURCE/'manifest.json');generated=[r for r in manifest if r['status']=='generated'];assert len(generated)==1489 and len(manifest)==1520;lookup={r['path']:r for r in natural}
 for r in generated:
  for key,finger in [('source_a','finger_a'),('source_b','finger_b')]:assert r[key] in lookup and lookup[r[key]]['finger']==str(r[finger])
 deps=[Path(__file__),Path(c.__file__),Path(b.__file__),Path(b.extract.__code__.co_filename),Path(annotations.__code__.co_filename),Path(annotations.__globals__['generator'].__file__),c.OUT/'best.pt',c.OUT/'completed.json',c.OUT/'protocol.json',c.OUT/'best_validation.json',b.OUT/'models.pkl',b.OUT/'validation_results.json',ROOT/'outputs/detector_nonlinear_ml_v1/models.pkl',ROOT/'outputs/detector_nonlinear_ml_v1/validation_results.json',SOURCE/'manifest.json',ROOT/'data/protocol_a_v1/images.csv']
 images={r['path']:r['sha256'] for r in natural};images.update({str((SOURCE/r['image']).relative_to(ROOT)):r['image_sha256'] for r in generated})
 protocol=dict(execution='serial CPU preprocessing and single-thread inference to avoid runtime contention; cached batches retained',scope='Frozen detection test, no fitting or threshold selection. CNN primary, two already fixed ML baselines contextual.',CNN_checkpoint_step=4000,thresholds=thresholds,counts=dict(natural=80,chimera=1489,processed=2978,generation_failures_separate=31),controls='Reconstruct exact frozen generator footprint from stored transform and cut; pixel-exact positive reconstruction asserted; source A cropped and source B warped/cropped as in train/validation. No cut reoptimization.',test_policy='20 detector-held-out fingers; these images were historically used in other recognition tasks, so not a project-wide untouched dataset. No detector training or threshold calibration on them.',hashes={str(p.relative_to(ROOT)):sha(p) for p in deps},image_hashes=images)
 b.freeze(OUT/'protocol.json',protocol)
 with (b.OUT/'models.pkl').open('rb') as f:linear=pickle.load(f)['models']['creste']
 with (ROOT/'outputs/detector_nonlinear_ml_v1/models.pkl').open('rb') as f:nonlinear=pickle.load(f)['models']['creste']
 model=c.Net().eval().to(device);state=torch.load(c.OUT/'best.pt',map_location='cpu',weights_only=False);assert state['step']==4000;model.load_state_dict(state['model']);del state
 # Replay fixed validation cases before any test inference, verifying exact input/model lineage.
 data=c.Data();specs=data.validation_specs();selected=[specs[0],specs[80],specs[82]];xx=torch.stack([data.tensor('validation',s)[0] for s in selected]).to(device)
 with torch.inference_mode():actual=model(xx).cpu().numpy()
 with np.load(c.OUT/'best_validation_scores.npz') as z:expected=dict(zip(z['sample_id'].tolist(),z['score'].tolist()))
 np.testing.assert_allclose(actual,[expected[s['sample_id']] for s in selected],atol=2e-4,rtol=2e-4);del xx,data
 write(OUT/'preflight.json',dict(validation_logits_replayed=True,detector_test_fingers_disjoint=True,thresholds_frozen=True,no_fitting=True))
 jobs=[dict(kind='natural',row=r) for r in natural]+[dict(kind='triplet',row=r) for r in generated];records=[];scores={n:[] for n in METHODS};ml_ids=[];cnn_ids=[];cache=OUT/'batch_cache';cache.mkdir(exist_ok=True)
 with nullcontext() as pool:
  for start in range(0,len(jobs),16):
   dest=cache/f'batch_{start:05d}.npz';meta=cache/f'batch_{start:05d}.json'
   if dest.exists() and meta.exists():
    rows=read(meta)
    with np.load(dest) as z:
     cnnscore=z['cnn'];linscore=z['linear'];nonscore=z['nonlinear']
   else:
    results=[task_work(task) for task in jobs[start:start+16]];items=[r for block in results for r in block];inputs=torch.from_numpy(np.stack([r['cnn'] for r in items])).float().to(device)
    with torch.inference_mode():cnnscore=model(inputs).cpu().numpy().astype(np.float64)
    valid=[r for r in items if r['ml_valid']];features=np.asarray([r['features'] for r in valid])
    with threadpool_limits(limits=1):linscore=b.score(linear,features);nonscore=nonlinear.decision_function(features)
    rows=[{k:v for k,v in r.items() if k not in ('cnn','features')} for r in items];write(meta,rows);tmp=dest.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,cnn=cnnscore,linear=linscore,nonlinear=nonscore)
    tmp.replace(dest)
   assert len(cnnscore)==len(rows);records.extend(rows);scores['CNN'].extend(cnnscore.tolist());scores['ML lineare'].extend(linscore.tolist());scores['Nonlinear ML'].extend(nonscore.tolist());cnn_ids.extend(r['sample_id'] for r in rows);ml_ids.extend(r['sample_id'] for r in rows if r['ml_valid'])
   if start%80==0:print(f'Test {min(start+16,len(jobs))}/{len(jobs)} source cases | {(time.monotonic()-started)/60:.1f}min',flush=True)
 assert len(records)==4547;labels={r['sample_id']:r['label'] for r in records};kinds={r['sample_id']:r['kind'] for r in records};results={}
 coverage=dict(ML_invalid=[r['sample_id'] for r in records if not r['ml_valid']],CNN_blank=[r['sample_id'] for r in records if not r['cnn_foreground_valid']],total=4547)
 for name in METHODS:
  ids=cnn_ids if name=='CNN' else ml_ids;s=np.asarray(scores[name]);y=np.asarray([labels[i] for i in ids]);kind=np.asarray([kinds[i] for i in ids]);profiles={cap:dict(threshold=t,errors=b.operating(y,s,kind,t)) for cap,t in thresholds[name].items()};results[name]=dict(curves=b.curves(y,s,kind),profiles=profiles,total=len(ids));np.savez_compressed(OUT/(name.replace(' ','_')+'_test.npz'),score=s,label=y,kind=kind,sample_id=np.asarray(ids))
 write(OUT/'test_results.json',results);write(OUT/'coverage.json',coverage)
 lines=['# Detector — frozen test','','CNN4000 checkpoint and all thresholds fixed on validation before test scoring.20 fingers excluded from detector training; no fitting, selection or recalibration. This test was already used for other project tasks: it is not a new independent holdout for the entire project.','', '| Model | Chimeras detected ↑ | Authentic false alarms ↓ | Control false alarms ↓ | Authentic EER ↓ | Control EER ↓ |','|---|---:|---:|---:|---:|---:|']
 for name,r in results.items():
  e=r['profiles']['0.05']['errors'];q=r['curves'];lines.append(f'| {name} | {100*(1-e["chimera"]["error_rate"]):.2f}% | {100*e["natural"]["error_rate"]:.2f}% | {100*e["processed"]["error_rate"]:.2f}% | {100*q["natural"]["eer"]:.2f}% | {100*q["processed"]["eer"]:.2f}% |')
 lines+=['','The5% profile is a nominal validation cap, not a test guarantee. Test:1,489 chimeras,80 authentic images,2,978 controls;31 generation failures reported separately. Controls reconstructed from frozen parameters with pixel-exact chimera verification; no reoptimization. The model receives the image, not construction masks.','', 'Test-curve EER is descriptive; the operating threshold remains validation-derived. Shared fingers/acquisitions prevent treating4,547 images as independent trials. Test does not select weights or thresholds. Generator detection does not establish identity understanding, physical realism or sensor PAD. Controls match area/alignment but not all fusion artifacts. Coverage and indeterminate cases are separate in JSON.']
 (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
 for p,h in {**protocol['hashes'],**protocol['image_hashes']}.items():assert sha(ROOT/p)==h,p
 write(OUT/'final_integrity.json',dict(frozen_inputs_unchanged=True,no_fitting=True,no_test_threshold_selection=True,validation_logits_replayed=True,positive_control_reconstruction_exact=True,seconds=time.monotonic()-started));print('\n'.join(lines),flush=True)
if __name__=='__main__':main()
