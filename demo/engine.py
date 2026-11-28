"""Demo adapter: frozen cached identification/claims; genuine live detector inference."""
import sys, json, hashlib, csv, io, random, threading
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[1]))
from repository_paths import Path
from functools import lru_cache
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];DEMO=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'scripts'/p) for p in ('evaluation','open_set','detection')]
import ferrara_network_fusion as closed
import ferrara_validation as ov
import image_cnn as detector
import torch
READ=lambda p:json.loads(p.read_text())
NAME={'mcc':'MCC regionale','dual':'MCC regionale + DualeOverlap','fragments':'MCC regionale + Frammenti'}
@lru_cache(maxsize=1)
def catalog():
 manifest=READ(ROOT/'outputs/generation/ferrara_test_fvc2002_v2/manifest.json');rows={r['query_id']:r for r in manifest if r['status']=='generated'}
 proto=READ(ROOT/'outputs/final_test_v1/nbis/protocol.json');groups=READ(ROOT/'outputs/open_set_ferrara_test_v1/test_groups.json')
 return rows,proto,groups
@lru_cache(maxsize=1)
def choices():return READ(closed.OUT/'validation_choices.json')
@lru_cache(maxsize=1)
def thresholds():return READ(ROOT/'outputs/ferrara_network_verification_v1/validation_thresholds.json')
@lru_cache(maxsize=1)
def open_candidate():return READ(ROOT/'outputs/open_set_targeted_rejection_validation_v1/frozen_candidate.json')
def pixel_key(im):
 a=np.asarray(im.convert('L'));return hashlib.sha256(str(a.shape).encode()+a.tobytes()).hexdigest()
def pair_scores(raw,n,harmonic=False):
 i,j=np.triu_indices(n,1)
 return ov.pair_scores(raw,i,j,harmonic) if n==16 else closed.transfer.pair_scores(raw,i,j,harmonic)
@lru_cache(maxsize=64)
def saved(q):
 rows,proto,_=catalog();assert q in rows
 with np.load(ROOT/'outputs/ferrara_transfer_v2/native'/f'{q}.npz') as z:g=z['mcc'].copy()
 with np.load(closed.OUT/'test_inference/scores'/f'{q}.npz') as z:d=z['dual'].copy();f=z['fragments'].copy()
 return g,d,f

from contextvars import ContextVar
LIVE_SCORES=ContextVar('demo_live_scores',default=None)
def cached(q):
 override=LIVE_SCORES.get()
 return override if override is not None else saved(q)

def closed_scores(q,method):
 g,d,f=cached(q);geom=pair_scores(g[1:],20,True)[None]
 if method=='mcc':return geom[0],geom[0]>0,1e-7
 neural=pair_scores(d if method=='dual' else f,20)[None];choice=choices()[NAME[method]];cfg=choice['families'][choice['selected_family']]['config'];score,valid,tol=closed.apply(closed.ingredients(geom,neural),cfg);return score[0],valid[0],tol

def ranking(scores,valid,ids,tol):
 i,j=np.triu_indices(len(ids),1);order=np.argsort(-np.where(valid,scores,-np.inf),kind='stable');finite=[int(k) for k in order if valid[k] and np.isfinite(scores[k])]
 top=[dict(pair=[ids[int(i[k])],ids[int(j[k])]],score=float(scores[k])) for k in finite[:3]]
 unique=bool(bool(finite) and sum(scores[k]>=scores[finite[0]]-tol for k in finite)==1)
 return top,unique

def identify(q,method='dual',protocol='closed',turn=0):
 rows,proto,groups=catalog();ids=proto['fingers']
 if protocol=='closed':
  scores,valid,tol=closed_scores(q,method);top,unique=ranking(scores,valid,ids,tol)
  return dict(kind='identification',names=top[0]['pair'] if top and unique else [],alternatives=top,unique=unique,protocol='closed',method=NAME[method],enrolled=ids,excluded=[],origin='cached',detail='Ranking reconstructed from frozen benchmark scores.')
 # Open-set two-method prototype uses exact published rules and gallery turns.
 if method not in ('dual','mcc','fragments'):raise ValueError('Unknown open-set method.')
 if turn not in range(5):raise ValueError('Unknown gallery round.')
 excluded=groups[turn];keep=[k for k,f in enumerate(ids) if f not in excluded];local=[ids[k] for k in keep];g,d,f=cached(q);region=g[1:,keep];support=region.max(0,initial=0);gs=pair_scores(region,16,True)[None]
 if method=='mcc':
  score=gs;valid=gs>0;tol=1e-7;ix,en=ov.proposals(score,valid,tol,support[None]);conf=support[ix[0]];threshold=READ(ROOT/'outputs/open_set_ferrara_test_v1/results.json')['MCC regionale']['profiles']['0.05']['threshold'];rule='Raw MCC support; validation 5% profile'
 else:
  candidate=open_candidate() if method=='dual' else READ(ROOT/'outputs/open_set_ferrara_test_v1/results.json')[NAME[method]];cfg=candidate['ranking_config'] if method=='dual' else candidate['config'];ns=pair_scores((d if method=='dual' else f)[:,:,keep],16)[None];score,valid,tol=ov.family_scores(closed.ingredients(gs,ns),cfg);ix,en=ov.proposals(score,valid,tol);ix=ix[0];en=en[0];gap=np.zeros(2)
  if len(region):
   for h,k in enumerate(ix):
    ri=int(region[:,k].argmax());a=region[ri,k];other=np.delete(region[ri],k).max(initial=0);gap[h]=(a-other)/max(a+other,1e-12)
  conf=support[ix]*np.maximum(gap,0) if method=='dual' else support[ix];threshold=candidate['threshold_calibrated_on_full_validation'] if method=='dual' else candidate['profiles']['0.05']['threshold'];rule='Support × relative margin; validation 3% profile' if method=='dual' else 'Raw MCC support; validation 5% profile'
 if method=='mcc':ix=ix[0];en=en[0]
 accepted=np.asarray(en)&(np.asarray(conf,dtype=np.float64)>=threshold);names=[local[int(k)] for k,yes in zip(ix,accepted) if yes];top,unique=ranking(score[0],valid[0],local,tol)
 return dict(kind='identification',names=names,alternatives=top,unique=unique,protocol='open',method=NAME[method],enrolled=local,excluded=excluded,turn=turn,origin='cached',rule=rule,threshold=float(threshold),supports=[dict(finger=local[int(k)],confidence=float(c),accepted=bool(y)) for k,c,y in zip(ix,conf,accepted)],detail='Rejection uses a frozen validation threshold. Scores are not probabilities.')

def verification(q,method,scenario,claims):
 _,proto,_=catalog();ids=proto['fingers'];claims=[int(f) for f in claims]
 expected=1 if scenario=='single' else 2
 if len(claims)!=expected or any(x not in ids for x in claims) or len(set(claims))!=len(claims):raise ValueError('Choose distinct identities from the gallery.')
 t=thresholds()[NAME[method]]
 if scenario=='pair':
  score,valid,_=closed_scores(q,method);i,j=np.triu_indices(20,1);a,b=sorted(ids.index(f) for f in claims);idx=int(np.flatnonzero((i==a)&(j==b))[0]);value=float(score[idx]) if valid[idx] and np.isfinite(score[idx]) else -3.;threshold=float(t['pair_threshold']);checks=[dict(names=claims,score=value,threshold=threshold,accepted=value>=threshold)]
 else:
  g,d,f=cached(q);identity=g[1:].max(0,initial=0).astype(float)
  if method!='mcc':
   neural=(d if method=='dual' else f).max(axis=(0,1),initial=-np.inf).astype(float);choice=choices()[NAME[method]];cfg=choice['families'][choice['selected_family']]['config'];a,_=closed.scaled(identity[None],cfg['family']);b,available=closed.scaled(neural[None],cfg['family']);w=cfg['geometry_weight'];identity=(w*a+(1-w)*b if available[0] else a)[0]
  threshold=float(t['finger']['0.01']['threshold']);checks=[dict(names=[finger],score=float(identity[ids.index(finger)]),threshold=threshold,accepted=bool(identity[ids.index(finger)]>=threshold)) for finger in claims]
 return dict(kind='verification',scenario=scenario,method=NAME[method],checks=checks,all_accepted=all(x['accepted'] for x in checks),origin='cached',detail='Claims use frozen validation thresholds. Single-identity and dual-access views share the same identity comparisons.')

LOCK=threading.Lock()
@lru_cache(maxsize=2)
def detection_model(variant='crop'):
 torch.set_num_threads(1);model=detector.Net().eval();folder=ROOT/('outputs/detector_crop_v1/crop' if variant=='crop' else 'outputs/detector_cnn_v1');state=torch.load(folder/'best.pt',map_location='cpu',weights_only=False);assert state['step']==(3750 if variant=='crop' else 4000);model.load_state_dict(state['model']);threshold=READ(folder/'best_validation.json')['metrics']['profiles']['0.05']['threshold'];return model,float(threshold)
def detect(path,variant='crop'):
 if variant not in ('crop','baseline'):raise ValueError('Unknown detector.')
 with Image.open(path) as im:a=np.asarray(im.convert('L'))
 with LOCK:
  model,threshold=detection_model(variant);x,fg=detector.preprocess(detector.resize_pad(a))
  if not fg:return dict(kind='detection',valid=False,origin='live',message='No usable ridge foreground was found. No decision was made.')
  with torch.inference_mode():score=float(model(x[None])[0])
 return dict(kind='detection',valid=True,is_chimera=score>=threshold,score=score,threshold=threshold,origin='live',method='CNN + crop · seed42 · step3750' if variant=='crop' else 'CNN baseline · seed42 · step4000',detail='Live inference on the uploaded pixels. The threshold is frozen on FVC2002 validation; performance can change on other sensors and images.')

def prepare_examples():
 """Deterministic illustrative examples; all-cases catalog remains available by uploading original files."""
 from collections import Counter
 from PIL import Image
 rows,proto,groups=catalog();examples=[];index={};good=[];hard=[];zero=None
 for q,row in rows.items():
  s,v,t=closed_scores(q,'dual');tops,unique=ranking(s,v,proto['fingers'],t);true=sorted([int(row['finger_a']),int(row['finger_b'])]);correct=unique and tops[0]['pair']==true
  (good if correct else hard).append(q)
  if zero is None and any(set(true)<=set(group) for group in groups):zero=q
  path=ROOT/'outputs/generation/ferrara_test_fvc2002_v2'/row['image']
  with Image.open(path) as im:index[pixel_key(im)]=dict(qid=q,kind='chimera')
 chosen=good[:4]+hard[:2]
 rng=random.Random(42);pool=[q for q in rows if q not in chosen];chosen+=rng.sample(pool,2)
 if zero not in chosen:chosen.append(zero)
 for n,q in enumerate(chosen,1):
  row=rows[q];src=ROOT/'outputs/generation/ferrara_test_fvc2002_v2'/row['image'];name=f'campione_{n:02d}.png';dest=DEMO/'examples'/name
  with Image.open(src) as im:im.convert('L').save(dest)
  examples.append(dict(id=f'esempio_{n:02d}',label=f'Sample {n:02d}',file=name,qid=q,kind='chimera',selection='illustrative success' if q in good[:4] else 'illustrative error' if q in hard[:2] else 'additional sample'))
 records=list(csv.DictReader((ROOT/'data/protocol_a_v1/images.csv').open()));natural=[r for r in records if r['split']=='test' and r['active']=='1' and 1<=int(r['scan'])<=4]
 for row in natural:
  with Image.open(ROOT/row['path']) as im:index[pixel_key(im)]=dict(qid=None,kind='natural',finger=int(row['finger']))
 for row in natural[:4]:
  n=len(examples)+1;name=f'campione_{n:02d}.png'
  with Image.open(ROOT/row['path']) as im:im.convert('L').save(DEMO/'examples'/name)
  examples.append(dict(id=f'esempio_{n:02d}',label=f'Sample {n:02d}',file=name,qid=None,kind='natural',finger=int(row['finger']),selection='illustrative authentic image'))
 (DEMO/'data/image_index.json').write_text(json.dumps(index,indent=2)+'\n');(DEMO/'data/examples.json').write_text(json.dumps(examples,indent=2)+'\n')
 (DEMO/'data/preparation.json').write_text(json.dumps(dict(examples=len(examples),indexed_chimeras=len(rows),indexed_authentics=len(natural),selection='4 first correct,2 first incorrect,2 seeded random,one same-exclusion-group if needed,4 authentic; illustrative, not a new evaluation or random representative sample',gallery_fingers=proto['fingers']),indent=2)+'\n')
 print('Examples prepared:',len(examples),flush=True)
if __name__=='__main__':prepare_examples()
