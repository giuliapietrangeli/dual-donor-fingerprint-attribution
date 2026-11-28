"""Two additional paired detector crop seeds. Default: preflight only. --train user launch."""
import argparse, copy, random, time
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
from types import SimpleNamespace
import numpy as np
import torch
import cv2
import crop_comparison as q
import image_cnn as c
import baseline_ml as b
ROOT=b.ROOT;OUT=ROOT/'outputs/detector_crop_multiseed_v1';SEEDS=[43,44];ARMS=['controllo','crop']
def seed_all(seed):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 if torch.backends.mps.is_available():torch.mps.manual_seed(seed)
def recipes(data,seed):
 rng=random.Random(seed);plan=[];cycle=[]
 for step in range(4000):
  batch=[]
  for j in range(12):
   ix=rng.randrange(len(data.fusions['train']));ss=rng.randrange(2**31);batch.append(dict(kind='chimera',index=ix,label=1,seed=ss))
   if j<6:batch.append(dict(kind='control_a' if rng.randrange(2)==0 else 'control_b',index=ix,label=0,seed=ss))
  for j in range(6):
   if not cycle:cycle=data.fingers.copy();rng.shuffle(cycle)
   finger=cycle.pop();batch.append(dict(kind='natural',index=data.natural_index[finger,rng.randrange(1,5)],label=0,seed=rng.randrange(2**31)))
  rng.shuffle(batch);assert len(batch)==24 and sum(r['label'] for r in batch)==12;plan.append(batch)
 return plan

def summarize():
 results={'42':b.read(ROOT/'outputs/detector_crop_v1/completed.json')}
 for seed in SEEDS:results[str(seed)]=b.read(OUT/f'seed_{seed}/completed.json')
 def values(r,final=False):
  m=r['final']['metrics'] if final else r['best']['metrics'];e=m['profiles']['0.05']['errors']
  return dict(detection=100*(1-e['chimera']['error_rate']),natural_fp=100*e['natural']['error_rate'],processed_fp=100*e['processed']['error_rate'],processed_eer=100*m['curves']['processed']['eer'])
 lines=['# Rilevatore crop: tre seed appaiati — validation','','Seed42 already completed; additional repeats43/44. Each seed changes initialization, dropout, sampling and augmentation seeds. Within each control/crop pair, initial weights, sampling plan,4,000 updates and all other settings are identical. No test or external data evaluated.','', '| Seed | Version | Best step | Chimeras detected ↑ | Authentic FP ↓ | Control FP ↓ | Control EER ↓ |','|---|---|---:|---:|---:|---:|---:|']
 for seed,arms in results.items():
  for arm,r in arms.items():
   v=values(r);lines.append(f'| {seed} | {arm} | {r["best"]["step"]} | {v["detection"]:.2f}% | {v["natural_fp"]:.2f}% | {v["processed_fp"]:.2f}% | {v["processed_eer"]:.2f}% |')
 aggregate={}
 for mode,final in [('best_validation',False),('final_4000',True)]:
  aggregate[mode]={};lines+=['',f'## {mode}: media ± deviazione standard campionaria sui tre seed','','| Measure | Control | Crop | Differenza paired crop − control, punti percentuali |','|---|---:|---:|---:|']
  for metric in ['detection','natural_fp','processed_fp','processed_eer']:
   a=np.array([values(arms['controllo'],final)[metric] for arms in results.values()]);z=np.array([values(arms['crop'],final)[metric] for arms in results.values()]);delta=z-a
   stats=lambda x:dict(mean=float(x.mean()),sample_sd=float(x.std(ddof=1)),per_seed=x.tolist())
   aggregate[mode][metric]=dict(control=stats(a),crop=stats(z),paired_delta=stats(delta));lines.append(f'| {metric} | {a.mean():.2f} ± {a.std(ddof=1):.2f} | {z.mean():.2f} ± {z.std(ddof=1):.2f} | {delta.mean():+.2f} ± {delta.std(ddof=1):.2f} |')
 lines+=['','Best results use checkpoints and thresholds chosen on the same validation set: development estimates. Report every seed without selecting the most favorable. Standard deviation describes training variability, not a population confidence interval. Three seeds do not guarantee significance. Final4000 also compares a shared step; negative-only stress does not select weights. No automatic promotion of a seed to test. Published test results remain those of seed42.','', 'For four-direction, two-intensity stress see each seed REPORT.md: every model retains its ordinary-validation threshold. MPS does not guarantee bitwise reproducibility.']
 b.write(OUT/'results.json',dict(results=results,aggregate=aggregate));(OUT/'REPORT.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines[:14]),flush=True)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--train',action='store_true');p.add_argument('--device',choices=['mps','cpu'],default='mps');args=p.parse_args();torch.set_num_threads(4);cv2.setNumThreads(1);OUT.mkdir(exist_ok=True)
 parent=b.read(ROOT/'outputs/detector_crop_v1/protocol.json')
 for path,h in parent['hashes'].items():assert b.sha(ROOT/path)==h,path
 deps=[Path(__file__),Path(q.__file__),Path(c.__file__),Path(b.__file__),Path(q.perturb.__file__),ROOT/'outputs/detector_crop_v1/completed.json',ROOT/'outputs/detector_crop_v1/protocol.json',ROOT/'outputs/detector_crop_v1/preflight.json',c.OUT/'protocol.json',b.OUT/'protocol.json']
 protocol=dict(seeds=SEEDS,reference_seed=42,steps_per_arm=4000,arms=ARMS,config=copy.deepcopy(q.CONFIG),policy='Training/validation only. Identical paired initialization/sampling/augmentation seeds within each seed; seed varies both model and sampling between pairs. Fixed4000 updates, no early stop. Same best-validation selection and stress as seed42. No test or external evaluation. All seeds reported; no best-seed selection.',hashes={str(d.relative_to(ROOT)):b.sha(d) for d in deps},torch_version=torch.__version__)
 b.freeze(OUT/'protocol.json',protocol);data=q.Data();assert recipes(data,42)==b.read(c.OUT/'sampling_plan.json');plans={};signatures={};checks={}
 for seed in SEEDS:
  folder=OUT/f'seed_{seed}';folder.mkdir(exist_ok=True);plan=recipes(data,seed);b.freeze(folder/'sampling_plan.json',plan);plans[seed]=plan
  seed_all(seed);model=c.Net().eval();sig=c.signature(model);seed_all(seed);assert c.signature(c.Net())==sig;assert sig!=b.read(ROOT/'outputs/detector_crop_v1/preflight.json')['initial_signature'];signatures[seed]=sig
  applied=0;paired=0
  for batch in plan[:8]:
   for spec in batch:
    x,info=data.training_tensor(spec,False);assert torch.equal(x,data.tensor('train',spec,True)[0]);_,crop=data.training_tensor(spec,True)
    if crop['applied']:assert crop['minimum_guard_retained']>=.75;applied+=1
   for ctrl in [s for s in batch if s['kind'].startswith('control')]:
    pos=next(s for s in batch if s['kind']=='chimera' and s['index']==ctrl['index'] and s['seed']==ctrl['seed']);m1,i1=data.crop_mask(pos,data.raw('train',pos['kind'],pos['index'])[1]);m2,i2=data.crop_mask(ctrl,data.raw('train',ctrl['kind'],ctrl['index'])[1]);assert i1==i2 and ((m1 is None and m2 is None) or np.array_equal(m1,m2));paired+=1
   if applied>=4:break
  assert applied>=4 and paired>=6
  with torch.inference_mode():logits=model(torch.stack([data.training_tensor(s,True)[0] for s in plan[0][:2]]));assert logits.shape==(2,) and torch.isfinite(logits).all()
  checks[str(seed)]=dict(initial_signature=sig,paired_masks_checked=paired,applied_crops_checked=applied,no_optimizer_updates=True)
 assert signatures[43]!=signatures[44]
 b.write(OUT/'preflight.json',dict(seeds=checks,seed42_recipe_equivalent=True,no_training=True));print('Preflight43/44 passed: equal weights/plans within pairs, distinct seeds, protected crops, zero updates.',flush=True)
 if not args.train:return
 if args.device=='mps' and not torch.backends.mps.is_available():raise RuntimeError('MPS unavailable: run from the Mac Terminal.')
 specs=data.validation_specs();inputs=torch.empty((len(specs),1,320,320),dtype=torch.float16)
 for i,spec in enumerate(specs):
  inputs[i]=data.tensor('validation',spec)[0].half()
  if i%1000==0:print(f'Cache validation {i}/{len(specs)}',flush=True)
 labels=np.asarray([s['label'] for s in specs]);kinds=np.asarray(['natural' if s['kind']=='natural' else 'chimera' if s['kind']=='chimera' else 'processed' for s in specs]);ids=np.asarray([s['sample_id'] for s in specs])
 for seed in SEEDS:
  # Isolate runtime settings without editing the frozen parent modules/files.
  q.OUT=OUT/f'seed_{seed}';q.CONFIG=copy.deepcopy(protocol['config']);q.CONFIG['seed']=seed;q.c=SimpleNamespace(**{**vars(c),'seed':lambda seed=seed:seed_all(seed)})
  b.freeze(q.OUT/'protocol.json',dict(parent_protocol_sha256=b.sha(OUT/'protocol.json'),seed=seed,config=q.CONFIG,initial_signature=signatures[seed],plan_sha256=b.sha(q.OUT/'sampling_plan.json'),hashes=protocol['hashes']))
  ph=b.sha(q.OUT/'protocol.json')
  for arm in ARMS:
   print(f'\nSEED {seed} — {arm} —4,000 updates',flush=True);data.crop_cache.clear();q.train_arm(arm,data,plans[seed],inputs,labels,kinds,ids,ph,args.device)
   initial=torch.load(q.OUT/arm/'initial_weights.pt',map_location='cpu',weights_only=False);test=c.Net();test.load_state_dict(initial);assert c.signature(test)==signatures[seed];del test,initial
  q.report()
 summarize()
 for path,h in protocol['hashes'].items():assert b.sha(ROOT/path)==h,path
 b.write(OUT/'completed.json',dict(seeds=SEEDS,reference_seed=42,no_test=True,no_external=True,all_four_trainings_completed=True,source_hashes_unchanged=True))
if __name__=='__main__':main()
