"""Paired overlap ablation from scratch. Default checks only; user passes --train."""
import argparse, json, random, hashlib, sys, time
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
import numpy as np
import torch
from torch.nn import functional as F
import ferrara_training_v2 as t
ROOT=t.ROOT;OUT=ROOT/'outputs/networks/ferrara_overlap_ablation_v1'
CONFIG=dict(seed=42,steps=18000,validation_every=1000,checkpoint_every=100,batch_chimeras=8,lr=1e-4,weight_decay=1e-4,arms={'con_penalita':.5,'senza_penalita':0.},initialization='same random seed42, from scratch, no previous weights',selection='best validation exact pair rank1, earliest tie; also compare at matched final step18000',early_stopping=False,scope='training and validation only; no test or fusion',reproducibility='shared explicit sampling/augmentation plan and initial tensors; restore CPU/Python/NumPy/MPS RNG on resume. MPS not guaranteed bitwise deterministic.')
def read(p):return json.loads(p.read_text())
def freeze(p,x):t.freeze(p,x)
def sig(model):
 h=hashlib.sha256()
 for k,v in model.state_dict().items():h.update(k.encode());h.update(v.cpu().numpy().tobytes())
 return h.hexdigest()
def seed():t.seed()
def plan(data):
 old=t.dual.CONFIG['steps']
 try:t.dual.CONFIG['steps']=CONFIG['steps'];return t.dual.make_plan(data)
 finally:t.dual.CONFIG['steps']=old

def loss_components(model,tensors):
 images,refs,targets,masks=tensors
 z=model.backbone(torch.cat([images,refs]));q,r=z[:len(images)],z[len(images):]
 logits=model.attention(q);weights=logits.flatten(2).softmax(-1)
 emb=F.normalize(model.project(torch.einsum('bhn,bcn->bhc',weights,q.flatten(2))),dim=-1)
 ref=F.normalize(model.project(r.mean((-1,-2))),dim=-1)
 identity=t.dual.identity_attention_loss(emb,logits,ref,targets,masks)
 overlap=t.dual.overlap_penalty(logits)
 return identity,overlap

def checks(data,recipes):
 a=t.batch(data,recipes[0]);b=t.batch(data,recipes[0]);assert all(torch.equal(x,y) for x,y in zip(a,b))
 seed();m=t.dual.Dual().eval();signature=sig(m);seed();other=t.dual.Dual().eval();assert sig(other)==signature
 small=(a[0][:2],a[1],a[2][:2],a[3][:2])
 with torch.inference_mode():
  identity,overlap=loss_components(m,small)
  swap=loss_components(m,(small[0],small[1],small[2].flip(1),small[3].flip(1)))
  assert torch.allclose(identity,swap[0],atol=1e-5) and torch.allclose(overlap,swap[1],atol=1e-5)
  total=identity+.5*overlap
  original=t.loss(m,small,'DualeOverlap');assert torch.allclose(total,original,atol=1e-6)
  assert torch.isfinite(total) and 0<=float(overlap)<=1
 return dict(zero_training_updates=True,initial_state_signature=signature,identical_initial_weights=True,identical_augmented_inputs=True,loss_permutation_invariant=True,positive_arm_matches_original_loss=True,identity_attention_loss=float(identity),overlap=float(overlap))

def validation(model,data,device,folder,step,annotate=False):
 weights=[]
 def hook(module,args,output):
  if isinstance(output,tuple):weights.append(output[1].flatten(2).softmax(-1).detach().cpu().numpy())
 handle=model.register_forward_hook(hook)
 try:summary=t.validate(model,data,device,'DualeOverlap',folder,step,save_scores=annotate)
 finally:handle.remove()
 w=np.concatenate(weights);assert len(w)==1441
 overlaps=np.minimum(w[:,0],w[:,1]).sum(1)
 stats=dict(mean_overlap=float(overlaps.mean()),median_overlap=float(np.median(overlaps)),p95_overlap=float(np.quantile(overlaps,.95)))
 if annotate:
  assigned=[];both=0
  for row,att in zip(data.validation,w):
   with np.load(t.SOURCE/'validation'/row['annotation']) as z:region=z['region']
   h,width=region.shape;s=min(1.,320/max(h,width));shape=(round(width*s),round(h*s));channels=[]
   for value in (1,2):
    mask=t.cv2.resize((region==value).astype('float32'),shape,interpolation=t.cv2.INTER_NEAREST);channels.append(t.base.pad(mask,0))
   gt=F.interpolate(torch.from_numpy(np.stack(channels))[None],size=(10,10),mode='area')[0].numpy().reshape(2,-1)
   mass=att@gt.T;best=[mass[0,0],mass[1,1]] if mass[0,0]+mass[1,1]>=mass[0,1]+mass[1,0] else [mass[0,1],mass[1,0]]
   assigned.extend(float(v) for v in best);both+=int(min(best)>.5)
  stats.update(mean_assigned_pure_mass=float(np.mean(assigned)),both_assigned_mass_over_half=both,annotation_use='diagnostic only after forward; never model input')
 summary.update(attention=stats);t.base.jsonwrite(folder/'metriche_ablation.json',summary);return summary

def train(arm,coefficient,data,recipes,protocol_hash,initial_signature,device):
 folder=OUT/arm;folder.mkdir(exist_ok=True);last=folder/'last.pt'
 if (folder/'completed.json').exists():assert read(folder/'completed.json')['protocol_hash']==protocol_hash;return
 seed();model=t.dual.Dual();assert sig(model)==initial_signature;model=model.to(device)
 opt=torch.optim.AdamW(model.parameters(),lr=CONFIG['lr'],weight_decay=CONFIG['weight_decay'])
 state=dict(step=0,validated_step=0,best=-1,best_step=None,history=[],validations=[],elapsed_seconds=0.)
 if last.exists():
  state=torch.load(last,map_location='cpu',weights_only=False);assert state['protocol_hash']==protocol_hash
  model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer'])
  torch.set_rng_state(state['torch_rng']);random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng']);torch.mps.set_rng_state(state['mps_rng'])
 else:t.base.checkpoint(folder/'initial_weights.pt',model.state_dict())
 started=time.monotonic();prior=state['elapsed_seconds']
 def snapshot(step):
  state.update(step=step,model=model.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),mps_rng=torch.mps.get_rng_state(),elapsed_seconds=prior+time.monotonic()-started,protocol_hash=protocol_hash,initial_state_signature=initial_signature,overlap_weight=coefficient)
  return state
 def validate_step(step):
  target=folder/f'check_{step:05d}';target.mkdir(exist_ok=True)
  result=validation(model,data,device,target,step);improved=result['ranks']['1']>state['best']
  state['validations'].append(dict(step=step,summary=result));state['validated_step']=step
  if improved:state['best']=result['ranks']['1'];state['best_step']=step;t.base.checkpoint(folder/'best.pt',snapshot(step))
  t.base.checkpoint(last,snapshot(step));t.base.jsonwrite(folder/'progress.json',dict(step=step,total=CONFIG['steps'],best=state['best'],best_step=state['best_step'],last_validation=result))
  emit(f"VALIDATION {arm}: step {step}/{CONFIG['steps']}, pair {result['percent_rank1']:.2f}%, overlap {result['attention']['mean_overlap']:.4f}; best {state['best']}/1441 at step {state['best_step']}")
 with (folder/'training.log').open('a',buffering=1) as log:
  def emit(s):print(s,flush=True);log.write(s+'\n')
  if state['step'] and state['step']%CONFIG['validation_every']==0 and state['validated_step']<state['step']:validate_step(state['step'])
  for step in range(state['step']+1,CONFIG['steps']+1):
   tensors=tuple(x.to(device) for x in t.batch(data,recipes[step-1]));model.train();opt.zero_grad(set_to_none=True)
   identity,overlap=loss_components(model,tensors);value=identity+coefficient*overlap
   if not torch.isfinite(value):raise RuntimeError('Non-finite loss')
   value.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True);opt.step()
   state['history'].append(dict(step=step,loss=float(value.detach().cpu()),identity_attention=float(identity.detach().cpu()),overlap=float(overlap.detach().cpu())))
   if step%CONFIG['validation_every']==0:validate_step(step)
   elif step%CONFIG['checkpoint_every']==0:t.base.checkpoint(last,snapshot(step))
   if step%100==0:
    elapsed=time.monotonic()-started;done=step-state.get('resume_step',0);eta=elapsed/max(done,1)*(CONFIG['steps']-step)
    emit(f'{arm} {step}/{CONFIG["steps"]} | loss {float(value.detach().cpu()):.4f} | elapsed {elapsed/60:.1f} min | estimated remaining {eta/60:.1f} min (validation included in the average)')
  # Same final budget and independently selected best are both reported.
  selected=torch.load(folder/'best.pt',map_location='cpu',weights_only=False);model.load_state_dict(selected['model']);dest=folder/'best_diagnostics';dest.mkdir(exist_ok=True)
  diagnostic=validation(model,data,device,dest,selected['step'],annotate=True)
  assert diagnostic['ranks']['1']==state['best']
  t.base.jsonwrite(folder/'completed.json',dict(protocol_hash=protocol_hash,steps=CONFIG['steps'],best_step=state['best_step'],best=diagnostic,final=state['validations'][-1],initial_state_signature=initial_signature,overlap_weight=coefficient))
 del model,opt
 torch.mps.empty_cache()

def report():
 rows={arm:read(OUT/arm/'completed.json') for arm in CONFIG['arms']}
 lines=['# Ablation overlap — primo seed','','Two trainings from scratch, seed42, identical initial weights and sampling plan;18,000 updates each. No test or fusion.','', '| Version | Best step validation | Exact-pair Rank1 ↑ | Overlap mean ↓ | Massa pura assegnata ↑ | Coppia rank1 at step18.000 ↑ |','|---|---:|---:|---:|---:|---:|']
 for arm,r in rows.items():
  m=r['best'];a=m['attention'];lines.append(f'| {arm} | {r["best_step"]} | {m["percent_rank1"]:.2f}% | {a["mean_overlap"]:.4f} | {100*a["mean_assigned_pure_mass"]:.2f}% | {r["final"]["summary"]["percent_rank1"]:.2f}% |')
 lines+=['','One seed: preliminary evidence, not robustness to training variability. Removing the overlap penalty retains pure-region supervision and permutation-invariant recognition loss. Only the overlap term changes in this configuration. Best checkpoints use validation, not independent evaluation. Complete curves permit same-update comparisons. No test starts automatically.']
 (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n');t.base.jsonwrite(OUT/'completed.json',rows);print('\n'.join(lines),flush=True)

def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--train',action='store_true');args=parser.parse_args()
 torch.set_num_threads(4);t.cv2.setNumThreads(1);OUT.mkdir(exist_ok=True)
 data=t.Data();data.verify_cases(full=False);recipes=plan(data)
 freeze(OUT/'sampling_plan.json',recipes)
 deps=[Path(__file__),Path(t.__file__),Path(t.dual.__file__),Path(t.base.__file__)]
 freeze(OUT/'protocol.json',dict(config=CONFIG,versions=dict(torch=torch.__version__,numpy=np.__version__),hashes={**data.hashes,**{str(p.relative_to(ROOT)):t.base.sha(p) for p in deps}},plan_sha256=t.base.sha(OUT/'sampling_plan.json')))
 check=checks(data,recipes);t.base.jsonwrite(OUT/'preflight.json',check);print('CHECKS PASSED: equal weights/samples, correct symmetric loss; zero updates.',flush=True)
 if not args.train:return
 if not torch.backends.mps.is_available():raise RuntimeError('MPS unavailable: launch from the Mac Terminal.')
 data.verify_cases(full=True)
 protocol_hash=t.base.sha(OUT/'protocol.json')
 for arm,coefficient in CONFIG['arms'].items():train(arm,coefficient,data,recipes,protocol_hash,check['initial_state_signature'],'mps')
 report()
if __name__=='__main__':main()
