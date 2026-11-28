"""Shared runtime support retained for the Ferrara-v2 workflow; no standalone experiment."""
"""Controlled overlap-penalty variant of direct dual-donor training. Default preflight only; --train explicitly required."""
import argparse, json, random, time, platform, sys
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
import cv2, numpy as np
from PIL import Image, ImageDraw
import torch, torchvision
from torch import nn
from torch.nn import functional as F
import training_support as v2
ROOT=v2.ROOT;FUS=v2.FUS;VAL=v2.VAL
CONFIG=dict(name='R18-Dual-Overlap-v1',seed=42,steps=2000,batch_chimeras=8,checkpoint_every=50,validation_every=200,lr=1e-4,weight_decay=1e-4,temperature=.1,attention_weight=.1,embedding=128,reference_negatives=8,initialization='random, no pretrained/v2 weights',selection='exact unordered donor pair on1492 generated validation chimeras; earliest tie',architecture='ResNet18 spatial backbone; two spatial softmax attention maps; shared128 projection with global-average reference encoder',loss='minimum over two donor assignments of gallery cross-entropy plus0.1 supervised attention cross-entropy. Training masks only; no masks provided to validation predictor.',augmentation=v2.CONFIG['augmentation'],overlap_weight=.5,overlap_definition='sum(min(spatial_softmax_head1,spatial_softmax_head2)), mean over batch; symmetric,0 disjoint/1 identical',comparison='New weights from same random initialization and same2000-step plan as R18-Dual-v1; only explicit overlap term added',duration='2000 fixed updates; no automatic extension',scope='Train60 fingers; validation20 for development; test blocked; no NBIS distillation in this first direct-task experiment',
    query_support='Augmentation uses nonwhite support of the whole chimera including blend. Pure maps supervise attention only, never whiten/remove the blend from the query.')
NAME=CONFIG['name']
class Dual(nn.Module):
 def __init__(self):
  super().__init__();base=v2.model();self.backbone=nn.Sequential(*list(base.children())[:-2]);self.attention=nn.Conv2d(512,2,1);self.project=nn.Linear(512,128)
 def forward(self,x,reference=False):
  z=self.backbone(x)
  if reference:return F.normalize(self.project(z.mean(dim=(-1,-2))),dim=-1)
  logits=self.attention(z);weights=logits.flatten(2).softmax(-1);pooled=torch.einsum('bhn,bcn->bhc',weights,z.flatten(2));return F.normalize(self.project(pooled),dim=-1),logits

def pair_prediction(scores,ids):
 # Inputs are two vectors of identity scores, no ground truth or generator map.
 ranked=[]
 for i in range(len(ids)):
  for j in range(i+1,len(ids)):
   score=max(float(scores[0,i]+scores[1,j]),float(scores[0,j]+scores[1,i]));ranked.append((score,[ids[i],ids[j]]))
 ranked.sort(key=lambda r:(-r[0],r[1]));tie=abs(ranked[0][0]-ranked[1][0])<=1e-7
 return None if tie else ranked[0][1],ranked

def dual_loss(emb,logits,ref,targets,masks):
 scores=torch.einsum('bhd,nd->bhn',emb,ref)/CONFIG['temperature'];a,b=targets[:,0],targets[:,1]
 def ce(head,target):return F.cross_entropy(scores[:,head],target,reduction='none')
 shape=logits.shape[-2:];gt=F.interpolate(masks.float(),size=shape,mode='area').flatten(2);gt=gt/gt.sum(-1,keepdim=True).clamp_min(1e-8);logatt=logits.flatten(2).log_softmax(-1)
 cost0=ce(0,a)+ce(1,b)+.1*(-(gt[:,0]*logatt[:,0]).sum(-1)-(gt[:,1]*logatt[:,1]).sum(-1))
 cost1=ce(0,b)+ce(1,a)+.1*(-(gt[:,1]*logatt[:,0]).sum(-1)-(gt[:,0]*logatt[:,1]).sum(-1))
 return torch.minimum(cost0,cost1).mean()

identity_attention_loss=dual_loss

def overlap_penalty(logits):
 weights=logits.flatten(2).softmax(-1)
 return torch.minimum(weights[:,0],weights[:,1]).sum(-1).mean()

def dual_loss(emb,logits,ref,targets,masks):
 return identity_attention_loss(emb,logits,ref,targets,masks)+CONFIG['overlap_weight']*overlap_penalty(logits)

def augmented_chimera(pixels,pure,seed):
 # Same moderate affine/intensity policy as v2, but retain >=95% of EACH donor.
 for trial in range(8):
  a,p=v2.augment(pixels,(pixels<255),seed+trial*97)
  mat=cv2.getRotationMatrix2D((159.5,159.5),p['angle'],1);mat[:,2]+=[p['dx'],p['dy']]
  masks=np.stack([cv2.warpAffine(v2.pad(m.astype(np.uint8),0),mat,(320,320),flags=cv2.INTER_NEAREST,borderValue=0) for m in pure])
  if all(masks[j].sum()>=.95*pure[j].sum() for j in range(2)):return a,masks
 # Deterministic identity fallback, retain every annotated donor pixel.
 return v2.pad(pixels),np.stack([v2.pad(m.astype(np.uint8),0) for m in pure])


def make_plan(data):
 rng=random.Random(42);pools={f:[] for f in data.train_fingers}
 for i,r in enumerate(data.manifest):
  if r['status']=='generated':
   for side in ['a','b']:pools[int(r['finger_'+side])].append((i,side))
 cycle=[];plan=[]
 for step in range(CONFIG['steps']):
  samples=[]
  for j in range(8):
   if not cycle:cycle=data.train_fingers.copy();rng.shuffle(cycle)
   first=cycle.pop();i,side=rng.choice(pools[first]);r=data.manifest[i];a,b=int(r['finger_a']),int(r['finger_b'])
   samples.append(dict(case_index=i,anchor_balanced_finger=first,anchor_side=side,donors=[a,b],augmentation_seed=rng.randrange(2**31-2000)))
  donors=sorted({f for r in samples for f in r['donors']});others=[f for f in data.train_fingers if f not in donors];refs=donors+rng.sample(others,8);rng.shuffle(refs)
  plan.append(dict(samples=samples,references=[dict(finger=f,scan=rng.randrange(5,9),seed=rng.randrange(2**31)) for f in refs]))
 return plan




# Support module: historical standalone execution intentionally disabled.
