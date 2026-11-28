"""Frozen crop CNN test; no fit or threshold calibration."""
import json, time, csv
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
import numpy as np
import torch
import cv2
import baseline_ml as b
import image_cnn as c
import frozen_test as old
ROOT=b.ROOT;PARENT=ROOT/'outputs/detector_crop_v1';OUT=ROOT/'outputs/detector_crop_test_v1'
def main():
 start=time.monotonic();OUT.mkdir(exist_ok=True);torch.set_num_threads(1);cv2.setNumThreads(1)
 completed=b.read(PARENT/'completed.json');selected=completed['crop']['best'];assert selected['step']==3750
 thresholds={k:v['threshold'] for k,v in selected['metrics']['profiles'].items()}
 deps=[Path(__file__),Path(c.__file__),Path(b.__file__),Path(old.__file__),PARENT/'protocol.json',PARENT/'crop/best.pt',PARENT/'crop/best_validation.json',old.SOURCE/'manifest.json',ROOT/'data/protocol_a_v1/images.csv']
 protocol=dict(checkpoint_step=3750,thresholds=thresholds,policy='Checkpoint and thresholds fixed on validation; no fitting, test selection or calibration. Compare frozen original CNN. External-database diagnosis motivated crop development; this is distinct from tuning on the main test.',hashes={str(p.relative_to(ROOT)):b.sha(p) for p in deps})
 b.freeze(OUT/'protocol.json',protocol)
 model=c.Net().eval();state=torch.load(PARENT/'crop/best.pt',map_location='cpu',weights_only=False);assert state['step']==3750;model.load_state_dict(state['model']);del state
 data=c.Data();specs=data.validation_specs();ss=[specs[0],specs[80],specs[82]]
 with np.load(PARENT/'crop/best_validation_scores.npz') as z:expected=dict(zip(z['sample_id'].tolist(),z['score'].tolist()))
 with torch.inference_mode():actual=model(torch.stack([data.tensor('validation',s)[0] for s in ss])).numpy()
 np.testing.assert_allclose(actual,[expected[s['sample_id']] for s in ss],atol=2e-4,rtol=2e-4);del data
 rows=list(csv.DictReader((ROOT/'data/protocol_a_v1/images.csv').open()));natural=[r for r in rows if r['split']=='test' and r['active']=='1' and 1<=int(r['scan'])<=4];assert len(natural)==80
 generated=[r for r in b.read(old.SOURCE/'manifest.json') if r['status']=='generated'];assert len(generated)==1489
 testids={r['path'] for r in natural};assert all(r['source_a'] in testids and r['source_b'] in testids for r in generated)
 jobs=[dict(kind='natural',row=r) for r in natural]+[dict(kind='triplet',row=r) for r in generated];records=[];scores=[]
 cache=OUT/'cache';cache.mkdir(exist_ok=True)
 for startidx in range(0,len(jobs),16):
  dest=cache/f'{startidx:05d}.npz';meta=dest.with_suffix('.json')
  if dest.exists() and meta.exists():
   rr=b.read(meta)
   with np.load(dest) as z:sc=z['score']
  else:
   items=[item for task in jobs[startidx:startidx+16] for item in old.task_work(task)]
   with torch.inference_mode():sc=model(torch.from_numpy(np.stack([r['cnn'] for r in items])).float()).numpy().astype(float)
   rr=[{k:v for k,v in r.items() if k not in ('cnn','features')} for r in items];b.write(meta,rr);np.savez_compressed(dest,score=sc)
  records.extend(rr);scores.extend(sc)
  if startidx%160==0:print(f'Test {min(startidx+16,len(jobs))}/{len(jobs)} source groups',flush=True)
 s=np.asarray(scores);ids=np.asarray([r['sample_id'] for r in records]);kinds=np.asarray([r['kind'] for r in records]);y=np.asarray([r['label'] for r in records]);assert len(s)==4547
 result=dict(step=3750,curves=b.curves(y,s,kinds),profiles={cap:dict(threshold=t,errors=b.operating(y,s,kinds,t)) for cap,t in thresholds.items()})
 np.savez_compressed(OUT/'scores_test.npz',score=s,label=y,kind=kinds,sample_id=ids);b.write(OUT/'test_results.json',result)
 with np.load(old.OUT/'CNN_test.npz') as z:
  assert np.array_equal(ids,z['sample_id']) and np.array_equal(y,z['label']) and np.array_equal(kinds,z['kind'])
 baseline=b.read(old.OUT/'test_results.json')['CNN'];lines=['# CNN detector: test comparison','','Checkpoints and thresholds chosen on validation and frozen before scoring. No training, calibration or selection on test.','', '| Method | Chimeras detected ↑ | Authentic FP ↓ | Control FP ↓ | Control EER ↓ |','|---|---:|---:|---:|---:|']
 for name,r in [('CNN precedente',baseline),('CNN con crop',result)]:
  e=r['profiles']['0.05']['errors'];lines.append(f'| {name} | {100*(1-e["chimera"]["error_rate"]):.2f}% | {100*e["natural"]["error_rate"]:.2f}% | {100*e["processed"]["error_rate"]:.2f}% | {100*r["curves"]["processed"]["eer"]:.2f}% |')
 lines+=['','Comparing multiple validation-fixed methods on one test is a shared benchmark, not automatically leakage or test tuning. External diagnosis motivated augmentation; later evaluations on those databases are post-diagnosis checks. One seed; samples correlated by finger/acquisition. Test EER is descriptive; operating thresholds remain validation-derived.']
 (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
 for p,h in protocol['hashes'].items():assert b.sha(ROOT/p)==h,p
 b.write(OUT/'final_integrity.json',dict(validation_replay=True,matched_test_ids=True,unchanged_dependencies=True,no_fitting=True,no_test_calibration=True,seconds=time.monotonic()-start));print('\n'.join(lines),flush=True)
if __name__=='__main__':main()
