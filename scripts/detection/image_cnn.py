"""Small from-scratch single-image detector. Default preflight; --train user-launched."""
import argparse, json, random, time, sys
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
from functools import lru_cache
import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
import baseline_ml as b
ROOT=b.ROOT;SOURCE=b.SOURCE;OUT=ROOT/'outputs/detector_cnn_v1'
CONFIG=dict(seed=42,steps=4000,batch=dict(chimera=12,natural=6,processed=6),lr=3e-4,weight_decay=1e-3,validation_every=250,save_every=50,patience=6,minimum_improvement=1,selection='maximum detected validation chimeras at threshold controlling each negative subtype at nominal5%; earliest tie',early_stop='6 validation checks without increasing detected count; also keep last',augmentation=dict(rotation=8,translation=4,contrast=[.9,1.1],gamma=[.95,1.05],brightness=[-5,5],retained_guard_fraction=.95,tries=8),architecture='five blocks with channels16/32/48/64/96, each two3x3 convs, stride2 in first, GroupNorm, SiLU; global average pooling, dropout0.2, one logit',input='one320x320 grayscale channel, local contrast normalization, autonomous foreground erosion; identical float16 quantization then float32 input across train/validation (CPU validation cache); no true mask/geometry/identity as input',cv_policy='No CNN hyperparameter search/CV. Fixed architecture and hyperparameters; original60 train/20 validation split. Validation selects checkpoint and thresholds; results are development estimates, not independent test.',scope='No test, pretrained weights, gallery, pair matcher or external datasets')
class Net(nn.Module):
 def __init__(self):
  super().__init__();layers=[];previous=1
  for ch in [16,32,48,64,96]:
   layers.extend([nn.Conv2d(previous,ch,3,2,1,bias=False),nn.GroupNorm(8,ch),nn.SiLU(),nn.Conv2d(ch,ch,3,1,1,bias=False),nn.GroupNorm(8,ch),nn.SiLU()]);previous=ch
  self.features=nn.Sequential(*layers);self.classifier=nn.Sequential(nn.Dropout(.2),nn.Linear(96,1))
 def forward(self,x):return self.classifier(self.features(x).mean((-1,-2))).squeeze(-1)
def read(p):return b.read(p)
def sha(p):return b.sha(p)
def write(p,x):b.write(p,x)
def checkpoint(p,state):
 tmp=p.with_suffix('.tmp');torch.save(state,tmp);tmp.replace(p)
def seed():random.seed(42);np.random.seed(42);torch.manual_seed(42)
def signature(model):
 import hashlib
 h=hashlib.sha256()
 for k,v in model.state_dict().items():h.update(k.encode());h.update(v.cpu().numpy().tobytes())
 return h.hexdigest()
def resize_pad(a,mask=False):
 h,w=a.shape;s=min(1.,320/max(h,w));im=cv2.resize(a,(round(w*s),round(h*s)),interpolation=cv2.INTER_NEAREST if mask else cv2.INTER_AREA) if s<1 else a.copy();dest=np.full((320,320),0 if mask else 255,dtype=im.dtype);y=(320-im.shape[0])//2;x=(320-im.shape[1])//2;dest[y:y+im.shape[0],x:x+im.shape[1]]=im;return dest

def preprocess(a):
 """Image-only preprocessing shared by all categories and by inference."""
 a=a.astype('float32')/255;mu=cv2.boxFilter(a,-1,(17,17));var=np.maximum(cv2.boxFilter(a*a,-1,(17,17))-mu*mu,0);mask=((var>80/255**2)&(mu<245/255)).astype('uint8');mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((13,13),'uint8'));n,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
 if n>1:mask=(labels==1+np.argmax(stats[1:,cv2.CC_STAT_AREA])).astype('uint8')
 mask=cv2.erode(mask,np.ones((5,5),'uint8'));norm=np.clip((a-mu)/np.maximum(np.sqrt(var),.02),-3,3)/3;norm[mask==0]=0
 assert np.isfinite(norm).all();return torch.from_numpy(norm.copy())[None].half().float(),bool(mask.any())

def augment(a,guards,seed_value):
 rng=np.random.default_rng(seed_value);chosen=None
 for _ in range(CONFIG['augmentation']['tries']):
  angle=float(rng.uniform(-8,8));dx,dy=rng.uniform(-4,4,2);mat=cv2.getRotationMatrix2D((159.5,159.5),angle,1);mat[:,2]+=[dx,dy];retained=[cv2.warpAffine(g.astype('uint8'),mat,(320,320),flags=cv2.INTER_NEAREST).sum()/max(g.sum(),1) for g in guards if g.any()]
  if retained and min(retained)>=.95:chosen=mat;break
 if chosen is None:chosen=np.array([[1.,0,0],[0,1.,0]])
 pixels=cv2.warpAffine(a,chosen,(320,320),flags=cv2.INTER_LINEAR,borderValue=255);sup=cv2.warpAffine((a<255).astype('uint8'),chosen,(320,320),flags=cv2.INTER_NEAREST)>0
 contrast=float(rng.uniform(.9,1.1));gamma=float(rng.uniform(.95,1.05));brightness=float(rng.uniform(-5,5));pixels=np.clip(((pixels.astype('float32')/255)**gamma*255-127.5)*contrast+127.5+brightness,0,255).astype('uint8');pixels[~sup]=255
 return pixels

class Data:
 def __init__(self):
  jobs,parent=b.prepare();self.parent=parent;self.natural={s:[j['row'] for j in jobs if j['kind']=='natural' and j['row']['split']==s] for s in ['train','validation']};self.fusions={s:[j['row'] for j in jobs if j['kind']=='triplet' and j['split']==s] for s in ['train','validation']};self.fingers=sorted({int(r['finger']) for r in self.natural['train']});self.natural_index={(int(r['finger']),int(r['scan'])):i for i,r in enumerate(self.natural['train'])}
  assert len(self.natural['train'])==240 and len(self.fusions['train'])==13550 and len(self.fusions['validation'])==1441
 @lru_cache(maxsize=24)
 def raw(self,split,kind,index):
  if kind=='natural':
   r=self.natural[split][index];assert sha(ROOT/r['path'])==r['sha256'];a=b.image(r['path']);guards=np.stack([a<245]);return resize_pad(a.astype('uint8')),np.stack([resize_pad(g.astype('uint8'),True)>0 for g in guards])
  r=self.fusions[split][index];ip=SOURCE/split/r['image'];ap=SOURCE/split/r['annotation'];assert sha(ip)==r['image_sha256'] and sha(ap)==r['annotation_sha256']
  with np.load(ap) as z:region=z['region']
  if kind=='chimera':
   with Image.open(ip) as im:a=np.asarray(im.convert('L'))
  else:
   source=b.image(r['source_a'] if kind=='control_a' else r['source_b'])
   if kind=='control_b':source=cv2.warpAffine(source,np.asarray(r['generator_info']['transform']),source.shape[::-1],borderValue=255)
   a=np.where(region>0,source,255).round().astype('uint8')
  guards=np.stack([resize_pad((region==k).astype('uint8'),True)>0 for k in (1,2,3)])
  return resize_pad(a),guards
 def tensor(self,split,spec,training=False):
  a,g=self.raw(split,spec['kind'],spec['index']);a=augment(a,g,spec['seed']) if training else a
  return preprocess(a)
 def validation_specs(self):
  result=[dict(kind='natural',index=i,label=0,sample_id='natural_'+r['finger']+'_'+r['scan']) for i,r in enumerate(self.natural['validation'])]
  for i,r in enumerate(self.fusions['validation']):
   for kind,label in [('chimera',1),('control_a',0),('control_b',0)]:result.append(dict(kind=kind,index=i,label=label,sample_id=r['query_id']+'_'+kind))
  return result

def recipes(data):
 rng=random.Random(42);plan=[];cycle=[]
 for step in range(CONFIG['steps']):
  batch=[]
  for j in range(12):
   ix=rng.randrange(len(data.fusions['train']));s=rng.randrange(2**31);batch.append(dict(kind='chimera',index=ix,label=1,seed=s))
   if j<6:batch.append(dict(kind='control_a' if rng.randrange(2)==0 else 'control_b',index=ix,label=0,seed=s))
  for j in range(6):
   if not cycle:cycle=data.fingers.copy();rng.shuffle(cycle)
   f=cycle.pop();batch.append(dict(kind='natural',index=data.natural_index[f,rng.randrange(1,5)],label=0,seed=rng.randrange(2**31)))
  rng.shuffle(batch);assert len(batch)==24 and sum(r['label'] for r in batch)==12;plan.append(batch)
 return plan

def preflight(data,plan):
 seed();model=Net().eval();sig=signature(model);seed();second=Net().eval();assert signature(second)==sig
 a=[data.tensor('train',r,True)[0] for r in plan[0][:2]];again=[data.tensor('train',r,True)[0] for r in plan[0][:2]];assert all(torch.equal(x,y) for x,y in zip(a,again))
 with torch.inference_mode():logits=model(torch.stack(a));loss=F.binary_cross_entropy_with_logits(logits,torch.tensor([r['label'] for r in plan[0][:2]],dtype=torch.float32));assert torch.isfinite(loss) and logits.shape==(2,)
 assert signature(model)==sig
 specs=data.validation_specs();assert len(specs)==4403
 # Validate same raw controls as the ML baseline for one source case.
 r=data.fusions['train'][0]
 with np.load(SOURCE/'train'/r['annotation']) as z:common=z['region']>0
 ref=np.where(common,b.image(r['source_a']),255).astype('uint8');np.testing.assert_array_equal(data.raw('train','control_a',0)[0],resize_pad(ref))
 result=dict(no_training_updates=True,deterministic_initial_weights=True,initial_signature=sig,deterministic_augmentation=True,finite_logits_loss=True,validation_images=4403,parameter_count=sum(p.numel() for p in model.parameters()),raw_control_matches_ml=True)
 write(OUT/'preflight.json',result);return result

def train(data,plan,protocol_hash,device):
 if (OUT/'completed.json').exists():assert read(OUT/'completed.json')['protocol_hash']==protocol_hash;print('Training already completed.',flush=True);return
 specs=data.validation_specs();inputs=torch.empty((len(specs),1,320,320),dtype=torch.float16);blank={k:0 for k in ['natural','processed','chimera']}
 for i,s in enumerate(specs):
  x,ok=data.tensor('validation',s);kind='processed' if s['kind'].startswith('control') else s['kind'];blank[kind]+=int(not ok);inputs[i]=x.half()
  if (i+1)%1000==0:print(f'Preprocessing validation {i+1}/4403',flush=True)
 # Preallocated float16 validation on CPU (~900MB), without a duplicate float32 stack.
 labels=np.asarray([s['label'] for s in specs]);kinds=np.asarray(['processed' if s['kind'].startswith('control') else s['kind'] for s in specs]);sampleids=np.asarray([s['sample_id'] for s in specs]);write(OUT/'validation_input_checks.json',dict(blank_foreground_counts=blank,total=4403))
 seed();model=Net().to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=CONFIG['lr'],weight_decay=CONFIG['weight_decay']);state=dict(step=0,validated_step=0,best=-1,best_step=None,bad_checks=0,history=[],validations=[],elapsed_seconds=0.)
 last=OUT/'last.pt'
 if last.exists():
  state=torch.load(last,map_location='cpu',weights_only=False);assert state['protocol_hash']==protocol_hash;model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);torch.set_rng_state(state['torch_rng']);random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng'])
  if device=='mps':torch.mps.set_rng_state(state['mps_rng'])
 else:checkpoint(OUT/'initial_weights.pt',model.state_dict())
 start=time.monotonic();prior=state['elapsed_seconds'];resume=state['step']
 def snapshot(step):
  state.update(step=step,model=model.state_dict(),optimizer=optimizer.state_dict(),torch_rng=torch.get_rng_state(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),mps_rng=torch.mps.get_rng_state() if device=='mps' else None,elapsed_seconds=prior+time.monotonic()-start,protocol_hash=protocol_hash,device=device);return state
 def validation(step):
  # Conversion per chunk avoids retaining all validation as GPU float32.
  model.eval();scores=[]
  with torch.inference_mode():
   for k in range(0,len(inputs),32):scores.append(model(inputs[k:k+32].float().to(device)).cpu().numpy())
  s=np.concatenate(scores).astype(np.float64);ts=b.thresholds(s,kinds);result=dict(detected=int((s[kinds=='chimera']>=ts['0.05']).sum()),total_chimeras=1441,curves=b.curves(labels,s,kinds),profiles={cap:dict(threshold=t,errors=b.operating(labels,s,kinds,t)) for cap,t in ts.items()})
  state['validated_step']=step;state['validations'].append(dict(step=step,metrics=result));improved=result['detected']>state['best'];state['bad_checks']=0 if improved else state['bad_checks']+1
  if improved:
   state['best']=result['detected'];state['best_step']=step;checkpoint(OUT/'best.pt',snapshot(step));write(OUT/'best_validation.json',dict(step=step,metrics=result));np.savez_compressed(OUT/'best_validation_scores.npz',score=s,label=labels,kind=kinds,sample_id=sampleids)
  checkpoint(last,snapshot(step));write(OUT/'history.json',dict(training=state['history'],validation=state['validations']));emit(f'VALIDATION {step}: chimeras detected {result["detected"]}/1441 ({100*result["detected"]/1441:.2f}%) | best step {state["best_step"]} | checks without improvement {state["bad_checks"]}/6')
 with (OUT/'training.log').open('a',buffering=1) as log:
  def emit(text):print(text,flush=True);log.write(text+'\n')
  if state['step'] and state['step']%250==0 and state['validated_step']<state['step']:validation(state['step'])
  if state['bad_checks']<CONFIG['patience']:
   for step in range(state['step']+1,CONFIG['steps']+1):
    batch=plan[step-1];arrays=[data.tensor('train',r,True)[0] for r in batch];x=torch.stack(arrays).to(device);y=torch.tensor([r['label'] for r in batch],dtype=torch.float32,device=device);model.train();optimizer.zero_grad(set_to_none=True);logits=model(x);loss=F.binary_cross_entropy_with_logits(logits,y)
    if not torch.isfinite(loss):raise RuntimeError('Non-finite loss')
    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);optimizer.step();state['history'].append(dict(step=step,loss=float(loss.detach().cpu())))
    if step%250==0:validation(step)
    elif step%50==0:checkpoint(last,snapshot(step))
    if step%50==0:
     elapsed=time.monotonic()-start;eta=elapsed/max(step-resume,1)*(CONFIG['steps']-step);emit(f'{step}/4000 updates | loss {float(loss.detach().cpu()):.4f} | elapsed {elapsed/60:.1f}min | estimated maximum remaining {eta/60:.1f}min')
    if state['bad_checks']>=CONFIG['patience']:emit('Early stopping: six validation checks without improvement.');break
  write(OUT/'completed.json',dict(protocol_hash=protocol_hash,steps=state['step'],best_step=state['best_step'],best_detected=state['best'],early_stopped=state['bad_checks']>=6,no_test=True,elapsed_seconds=prior+time.monotonic()-start))
 best=read(OUT/'best_validation.json');baseline=read(b.OUT/'validation_results.json');nonlinear=read(ROOT/'outputs/detector_nonlinear_ml_v1/validation_results.json')
 lines=['# Single-image CNN — validation only','','Small CNN trained from scratch on image pixels, same split and ML controls. No test. Checkpoint selection uses detection at a5% false-alarm profile for both negative subtypes: development performance, not independent confirmation.','',f'Best aggiornamento {best["step"]}.','', '| Method | Chimeras detected ↑ | Authentic false alarms ↓ | Control false alarms ↓ | Authentic EER ↓ | Control EER ↓ |','|---|---:|---:|---:|---:|---:|']
 for name,r in [('ML lineare',baseline['creste']),('Nonlinear ML',nonlinear['creste']),('CNN',best['metrics'])]:
  e=r['profiles']['0.05']['errors'];c=r['curves'];lines.append(f'| {name} | {100*(1-e["chimera"]["error_rate"]):.2f}% | {100*e["natural"]["error_rate"]:.2f}% | {100*e["processed"]["error_rate"]:.2f}% | {100*c["natural"]["eer"]:.2f}% | {100*c["processed"]["eer"]:.2f}% |')
 lines+=['','CNN uses augmentation and validation checkpoint selection; ML classifiers selected regularization through training CV. This is not an isolated architecture ablation or independent evaluation. Controls match footprint/alignment without eliminating all fusion artifacts. Good detection does not establish realism or donor identification. Test remains excluded; no external evaluation or new CNN starts automatically.']
 (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
 protocol=read(OUT/'protocol.json')
 for path,h in {**protocol['hashes'],**data.parent['hashes'],**data.parent['source_hashes']}.items():assert sha(ROOT/path)==h,path
 assert sha(OUT/'sampling_plan.json')==protocol['plan_sha256']
 write(OUT/'final_integrity.json',dict(source_hashes_unchanged=True,sampling_plan_unchanged=True,no_test=True,checkpoint_selection='validation only'))

def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--train',action='store_true');parser.add_argument('--device',choices=['mps','cpu'],default='mps');args=parser.parse_args();torch.set_num_threads(4);cv2.setNumThreads(1);OUT.mkdir(exist_ok=True)
 data=Data();plan=recipes(data);b.freeze(OUT/'sampling_plan.json',plan);deps=[Path(__file__),Path(b.__file__),b.OUT/'protocol.json',ROOT/'outputs/detector_nonlinear_ml_v1/validation_results.json']
 b.freeze(OUT/'protocol.json',dict(config=CONFIG,parent_ml_protocol_sha256=sha(b.OUT/'protocol.json'),plan_sha256=sha(OUT/'sampling_plan.json'),hashes={str(p.relative_to(ROOT)):sha(p) for p in deps},torch_version=torch.__version__,reproducibility='seed+sampling plan+optimizer/RNG snapshots; MPS not guaranteed bitwise deterministic',controls='same original/processed controls as ML; donor masks only construct controls and guard augmentation, never network inputs'))
 preflight(data,plan);print('CNN checks passed: equal weights/augmentation, finite loss, consistent controls; zero updates.',flush=True)
 if not args.train:return
 if args.device=='mps' and not torch.backends.mps.is_available():raise RuntimeError('MPS unavailable: launch from the Mac Terminal.')
 train(data,plan,sha(OUT/'protocol.json'),args.device)
if __name__=='__main__':main()
