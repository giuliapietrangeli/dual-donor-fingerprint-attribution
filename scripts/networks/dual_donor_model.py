"""Shared runtime support retained for the Ferrara-v2 workflow; no standalone experiment."""
"""Direct dual-donor training. Default preflight only; --train explicitly required."""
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
CONFIG=dict(name='R18-Dual-v1',seed=42,steps=2000,batch_chimeras=8,checkpoint_every=50,validation_every=200,lr=1e-4,weight_decay=1e-4,temperature=.1,attention_weight=.1,embedding=128,reference_negatives=8,initialization='random, no pretrained/v2 weights',selection='exact unordered donor pair on1492 generated validation chimeras; earliest tie',architecture='ResNet18 spatial backbone; two spatial softmax attention maps; shared128 projection with global-average reference encoder',loss='minimum over two donor assignments of gallery cross-entropy plus0.1 supervised attention cross-entropy. Training masks only; no masks provided to validation predictor.',augmentation=v2.CONFIG['augmentation'],duration='2000 fixed updates; no automatic extension',scope='Train60 fingers; validation20 for development; test blocked; no NBIS distillation in this first direct-task experiment',
    query_support='Augmentation uses nonwhite support of the whole chimera including blend. Pure maps supervise attention only, never whiten/remove the blend from the query.')
NAME=CONFIG['name']
class Dual(nn.Module):
 def __init__(self):
  super().__init__();base=v2.model();self.backbone=nn.Sequential(*list(base.children())[:-2]);self.attention=nn.Conv2d(512,2,1);self.project=nn.Linear(512,128)
 def forward(self,x,reference=False):
  z=self.backbone(x)
  if reference:return F.normalize(self.project(z.mean(dim=(-1,-2))),dim=-1)
  logits=self.attention(z);weights=logits.flatten(2).softmax(-1);pooled=torch.einsum('bhn,bcn->bhc',weights,z.flatten(2));return F.normalize(self.project(pooled),dim=-1),logits









# Support module: historical standalone execution intentionally disabled.
