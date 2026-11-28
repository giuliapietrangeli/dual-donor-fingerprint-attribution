"""Paired CNN crop-augmentation experiment. Default preflight; user --train."""
import argparse, json, time, hashlib, random
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
from collections import OrderedDict
import numpy as np
import cv2
import torch
from torch.nn import functional as F
import image_cnn as c
import baseline_ml as b
import validation_perturbations as perturb
ROOT=b.ROOT;OUT=ROOT/'outputs/detector_crop_v1'
CONFIG=dict(seed=42,steps=4000,validation_every=250,checkpoint_every=50,early_stopping=False,arms=['controllo','crop'],crop=dict(probability=.5,retained_common_range=[.75,.95],minimum_each_guard_fraction=.75,maximum_attempts=16,direction='uniform0..360',placement='before original affine/intensity augmentation',pairing='same crop key for chimera and its mono-donor control; true masks only protect labels, never model input'),selection='best ordinary validation detected-chimera count at nominal5% cap for each negative subtype; earliest tie. Stress metrics are not used to select checkpoints.',stress='same existing negative-only validation crop test:85/70% auto foreground, four directions, no contrast changes. Use each arm threshold calibrated on ordinary validation.',scope='Same CNN, initialization, sampling recipes, optimizer, loss, other augmentation and4000 updates. No original test or external data scoring.')
def read(p):return b.read(p)
def sha(p):return b.sha(p)
def write(p,x):b.write(p,x)
YY,XX=np.indices((320,320))
class Data(c.Data):
 def __init__(self):super().__init__();self.crop_cache=OrderedDict()
 def crop_mask(self,spec,guards):
  family='n' if spec['kind']=='natural' else 'f';key=(family,spec['index'],spec['seed'])
  if key in self.crop_cache:return self.crop_cache[key]
  digest=hashlib.sha256(f'crop-v1:{family}:{spec["index"]}:{spec["seed"]}'.encode()).digest();rng=np.random.default_rng(int.from_bytes(digest[:8],'little'));mask=None;info=dict(attempted=False,applied=False,retained_common=1.,minimum_guard_retained=1.)
  if rng.random()<.5:
   info['attempted']=True;common=np.any(guards,axis=0)
   for _ in range(16):
    fraction=float(rng.uniform(.75,.95));angle=float(rng.uniform(0,2*np.pi));projection=XX*np.cos(angle)+YY*np.sin(angle);cut=float(np.quantile(projection[common],1-fraction));candidate=projection>=cut;ret=[float((candidate&g).sum()/g.sum()) for g in guards if g.any()]
    if ret and min(ret)>=.75:
     mask=candidate;info.update(applied=True,retained_common=float((common&mask).sum()/common.sum()),minimum_guard_retained=min(ret));break
  self.crop_cache[key]=(mask,info)
  if len(self.crop_cache)>128:self.crop_cache.popitem(last=False)
  return mask,info
 def training_tensor(self,spec,enabled):
  a,g=self.raw('train',spec['kind'],spec['index']);info=dict(attempted=False,applied=False,retained_common=1.,minimum_guard_retained=1.)
  if enabled:
   mask,info=self.crop_mask(spec,g)
   if mask is not None:a=np.where(mask,a,255).astype('uint8');g=g&mask[None]
  a=c.augment(a,g,spec['seed']);tensor,_=c.preprocess(a);return tensor,info

def validate(model,inputs,labels,kinds,device):
 model.eval();parts=[]
 with torch.inference_mode():
  for k in range(0,len(inputs),32):parts.append(model(inputs[k:k+32].float().to(device)).cpu().numpy())
 s=np.concatenate(parts).astype(np.float64);ts=b.thresholds(s,kinds);result=dict(detected=int((s[kinds=='chimera']>=ts['0.05']).sum()),total_chimeras=1441,curves=b.curves(labels,s,kinds),profiles={cap:dict(threshold=t,errors=b.operating(labels,s,kinds,t)) for cap,t in ts.items()})
 for cap,p in result['profiles'].items():
  for neg in ['natural','processed']:assert p['errors'][neg]['errors']<=int(float(cap)*p['errors'][neg]['total'])
 return result,s

def stress(arm,model,data,device,threshold):
 folder=OUT/arm/'stress';folder.mkdir(exist_ok=True);specs=[s for s in data.validation_specs() if s['label']==0];variants=['baseline']+[f'ritaglio_{int(r*100):02d}_{a}' for r in perturb.RETENTION for a in perturb.ANGLES];scores=[]
 for k in range(0,len(specs),8):
  path=folder/f'batch_{k:05d}.npz'
  if path.exists():
   with np.load(path) as z:part=z['score']
  else:
   arrays=[]
   for spec in specs[k:k+8]:
    raw,_=data.raw('validation',spec['kind'],spec['index']);fg=c.preprocess(raw)[0].numpy()[0]!=0
    for variant in variants:modified,_=perturb.transform(raw,variant,fg);arrays.append(c.preprocess(modified)[0])
   out=[]
   with torch.inference_mode():
    for n in range(0,len(arrays),32):out.append(model(torch.stack(arrays[n:n+32]).to(device)).cpu().numpy())
   part=np.concatenate(out).astype(np.float64).reshape(-1,len(variants));tmp=path.with_suffix('.tmp')
   with tmp.open('wb') as f:np.savez_compressed(f,score=part)
   tmp.replace(path)
  scores.extend(part)
  if k%480==0:print(f'Stress {arm}: {min(k+8,len(specs))}/{len(specs)} base images',flush=True)
 scores=np.asarray(scores);kinds=np.asarray(['natural' if s['kind']=='natural' else 'processed' for s in specs]);result={v:{kind:dict(total=int((kinds==kind).sum()),false_alarms=int((scores[kinds==kind,j]>=threshold).sum()),rate=float((scores[kinds==kind,j]>=threshold).mean())) for kind in ['natural','processed']} for j,v in enumerate(variants)}
 write(folder/'results.json',dict(threshold_from_ordinary_validation=threshold,variants=result));np.savez_compressed(folder/'scores.npz',score=scores,kind=kinds,sample_id=np.asarray([s['sample_id'] for s in specs]),variants=np.asarray(variants));return result

def train_arm(arm,data,plan,inputs,labels,kinds,ids,protocol_hash,device):
 folder=OUT/arm;folder.mkdir(exist_ok=True)
 if (folder/'completed.json').exists():assert read(folder/'completed.json')['protocol_hash']==protocol_hash;return
 c.seed();model=c.Net().to(device);opt=torch.optim.AdamW(model.parameters(),lr=c.CONFIG['lr'],weight_decay=c.CONFIG['weight_decay']);state=dict(step=0,validated_step=0,best=-1,best_step=None,history=[],validations=[],elapsed_seconds=0.)
 last=folder/'last.pt'
 if last.exists():
  state=torch.load(last,map_location='cpu',weights_only=False);assert state['protocol_hash']==protocol_hash;model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);torch.set_rng_state(state['torch_rng']);random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng'])
  if device=='mps':torch.mps.set_rng_state(state['mps_rng'])
 else:c.checkpoint(folder/'initial_weights.pt',model.state_dict())
 start=time.monotonic();prior=state['elapsed_seconds'];resume=state['step']
 def snapshot(step):
  state.update(step=step,model=model.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),mps_rng=torch.mps.get_rng_state() if device=='mps' else None,elapsed_seconds=prior+time.monotonic()-start,protocol_hash=protocol_hash,arm=arm);return state
 with (folder/'training.log').open('a',buffering=1) as log:
  def emit(s):print(s,flush=True);log.write(s+'\n')
  def validation(step):
   metrics,scores=validate(model,inputs,labels,kinds,device);state['validated_step']=step;state['validations'].append(dict(step=step,metrics=metrics))
   if metrics['detected']>state['best']:
    state['best']=metrics['detected'];state['best_step']=step;c.checkpoint(folder/'best.pt',snapshot(step));write(folder/'best_validation.json',dict(step=step,metrics=metrics));np.savez_compressed(folder/'best_validation_scores.npz',score=scores,label=labels,kind=kinds,sample_id=ids)
   c.checkpoint(last,snapshot(step));write(folder/'history.json',dict(training=state['history'],validation=state['validations']));emit(f'VALIDATION {arm} {step}/4000: {metrics["detected"]}/1441 chimeras ({100*metrics["detected"]/1441:.2f}%) | best step{state["best_step"]}')
  if state['step'] and state['step']%250==0 and state['validated_step']<state['step']:validation(state['step'])
  for step in range(state['step']+1,4001):
   batch=plan[step-1];processed=[data.training_tensor(r,arm=='crop') for r in batch];x=torch.stack([v[0] for v in processed]).to(device);y=torch.tensor([r['label'] for r in batch],dtype=torch.float32,device=device);model.train();opt.zero_grad(set_to_none=True);loss=F.binary_cross_entropy_with_logits(model(x),y)
   if not torch.isfinite(loss):raise RuntimeError('Non-finite loss')
   loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step();state['history'].append(dict(step=step,loss=float(loss.detach().cpu()),crop_views=sum(v[1]['applied'] for v in processed),crop_attempts=sum(v[1]['attempted'] for v in processed)))
   if step%250==0:validation(step)
   elif step%50==0:c.checkpoint(last,snapshot(step))
   if step%50==0:
    elapsed=time.monotonic()-start;emit(f'{arm} {step}/4000 | loss {float(loss.detach().cpu()):.4f} | {elapsed/60:.1f}min elapsed | estimated remaining {elapsed/max(step-resume,1)*(4000-step)/60:.1f}min')
 best=read(folder/'best_validation.json');selected=torch.load(folder/'best.pt',map_location='cpu',weights_only=False);model.load_state_dict(selected['model']);model.eval();del selected
 extra=stress(arm,model,data,device,best['metrics']['profiles']['0.05']['threshold']);write(folder/'completed.json',dict(protocol_hash=protocol_hash,steps=4000,best=best,final=state['validations'][-1],stress=extra,crop_views_total=sum(r['crop_views'] for r in state['history']),elapsed_seconds=prior+time.monotonic()-start,no_test=True))
 del model,opt,state
 if device=='mps':torch.mps.empty_cache()

def report():
 results={arm:read(OUT/arm/'completed.json') for arm in CONFIG['arms']};lines=['# Controlled CNN comparison with/without crop — validation','','Two paired trainings from scratch,4000 updates, same plan/seed and architecture. Only crop insertion before original augmentation changes. No test or external database.','', '| Version | Best step | Chimeras detected ↑ | Authentic FP ↓ | Control FP ↓ | Control EER ↓ |','|---|---:|---:|---:|---:|---:|']
 for arm,r in results.items():
  m=r['best']['metrics'];e=m['profiles']['0.05']['errors'];lines.append(f'| {arm} | {r["best"]["step"]} | {100*(1-e["chimera"]["error_rate"]):.2f}% | {100*e["natural"]["error_rate"]:.2f}% | {100*e["processed"]["error_rate"]:.2f}% | {100*m["curves"]["processed"]["eer"]:.2f}% |')
 lines+=['','## Negative stress at the ordinary-validation threshold','','| Condizione | Control: FP originals / transformed ↓ | Crop: FP originals / transformed ↓ |','|---|---:|---:|']
 for variant in results['controllo']['stress']:
  cells=[]
  for arm in CONFIG['arms']:
   row=results[arm]['stress'][variant];cells.append(f'{100*row["natural"]["rate"]:.2f}% / {100*row["processed"]["rate"]:.2f}%')
  lines.append('| '+variant+' | '+' | '.join(cells)+' |')
 lines+=['','Checkpoint selection uses ordinary validation only, not stress results. Each version calibrates its own threshold under the same policy; identical numeric thresholds are not compared across score scales. Best and final4000 are in JSON: different best steps are not a same-step comparison. One seed and reused validation provide development evidence, not independent confirmation. No external recalibration.']
 (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n');write(OUT/'completed.json',results)
 protocol=read(OUT/'protocol.json')
 for path,h in protocol['hashes'].items():assert sha(ROOT/path)==h,path
 write(OUT/'final_integrity.json',dict(parent_inputs_unchanged=True,no_test=True,no_external_scoring=True,paired_budget=4000))
 print('\n'.join(lines[:10]),flush=True)

def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--train',action='store_true');parser.add_argument('--device',choices=['mps','cpu'],default='mps');args=parser.parse_args();torch.set_num_threads(4);cv2.setNumThreads(1);OUT.mkdir(exist_ok=True);data=Data();plan=read(c.OUT/'sampling_plan.json');assert plan==c.recipes(data) and len(plan)==4000
 deps=[Path(__file__),Path(c.__file__),Path(b.__file__),Path(perturb.__file__),c.OUT/'protocol.json',c.OUT/'sampling_plan.json',b.OUT/'protocol.json']
 b.freeze(OUT/'protocol.json',dict(config=CONFIG,original_config=c.CONFIG,hashes={str(p.relative_to(ROOT)):sha(p) for p in deps},torch_version=torch.__version__,source_policy='same train/validation parent records; no original/external test read'))
 # Preflight has no optimizer, backward or model update.
 checked=0;paired=False
 for batch in plan[:12]:
  for spec in batch:
   base,_=data.training_tensor(spec,False);reference=data.tensor('train',spec,True)[0];assert torch.equal(base,reference)
   _,info=data.training_tensor(spec,True)
   if info['applied']:assert info['minimum_guard_retained']>=.75;checked+=1
  for ctrl in [r for r in batch if r['kind'].startswith('control')]:
   pos=next(r for r in batch if r['kind']=='chimera' and r['index']==ctrl['index'] and r['seed']==ctrl['seed']);gp=data.raw('train','chimera',pos['index'])[1];gc=data.raw('train',ctrl['kind'],ctrl['index'])[1];mp,ip=data.crop_mask(pos,gp);mc,ic=data.crop_mask(ctrl,gc);assert ip==ic and ((mp is None and mc is None) or np.array_equal(mp,mc));paired=True
  if checked>=4:break
 assert checked>=4 and paired;c.seed();model=c.Net().eval();signature=c.signature(model);assert signature==read(c.OUT/'preflight.json')['initial_signature'];c.seed();other=c.Net().eval();assert c.signature(other)==signature
 with torch.inference_mode():x=torch.stack([data.training_tensor(r,True)[0] for r in plan[0][:2]]);logits=model(x);assert logits.shape==(2,) and torch.isfinite(logits).all()
 write(OUT/'preflight.json',dict(no_training_updates=True,control_inputs_identical_to_original=True,paired_crop_masks_equal=True,protected_regions_checked=checked,minimum_guard_retention=.75,initial_signature=signature,finite_forward=True));print('Preflight passed: identical control inputs, paired crops, protected contributions, equal initial weights. Zero updates.',flush=True)
 if not args.train:return
 if args.device=='mps' and not torch.backends.mps.is_available():raise RuntimeError('MPS unavailable: launch from the Mac Terminal.')
 specs=data.validation_specs();inputs=torch.empty((len(specs),1,320,320),dtype=torch.float16)
 for i,spec in enumerate(specs):inputs[i]=data.tensor('validation',spec)[0].half()
 labels=np.asarray([r['label'] for r in specs]);kinds=np.asarray(['natural' if r['kind']=='natural' else 'chimera' if r['kind']=='chimera' else 'processed' for r in specs]);ids=np.asarray([r['sample_id'] for r in specs]);ph=sha(OUT/'protocol.json')
 for arm in CONFIG['arms']:data.crop_cache.clear();train_arm(arm,data,plan,inputs,labels,kinds,ids,ph,args.device)
 report()
if __name__=='__main__':main()
