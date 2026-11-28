"""Shared runtime support retained for the Ferrara-v2 workflow; no standalone experiment."""
"""R18 v2: prepare/check data or explicitly train. Default never trains.

Run with --prepare-only first; --train is required for learning; --resume restores
model/optimizer and RNG states from an atomic checkpoint. Test pixels are blocked.
"""
import argparse, csv, hashlib, json, os, platform, random, sys, time
from functools import lru_cache
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch, torchvision
from torch.nn import functional as F
from resnet_factory import model
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/generation'))
from fingerprint_preprocessing import prepare
FUS=ROOT/'outputs/generation/fusioni_training_a_v1';VAL=ROOT/'outputs/validation_a_v1'
CONFIG=dict(version=2,seed=42,steps=2000,block=200,batch_triplets=16,lr=1e-4,weight_decay=1e-4,margin=.2,embedding=128,input=320,
    minimum_pure_pixels=8000,minimum_visible_pixels=4000,
    mix='8 whole,8 partial; Fusion replaces last4 partials (2A,2B); same recipes/masks/augmentations/initialization in both models',
    preprocessing='Prepare each original full image once; B authentic control gets recorded affine; mask after full preparation; no second segmentation/contrast of partials. Validation full preparation once then frozen original-coordinate half mask. Center-pad320, fixed intensity/127.5-1.',
    augmentation=dict(rotation_degrees=10,translation_pixels=8,contrast=[.9,1.1],gamma=[.95,1.05],brightness=[-5,5],minimum_support_retention=.95,max_geometry_trials=8,flips=False,elastic=False),
    selection='Highest correct top1 among320 validation halves; earliest checkpoint on ties',
    duration='2000 fixed updates/model,10 blocks of200; no automatic early stop or extension; manual interruption resumable',
    negative='random other training finger, same recipe across models; source1..4, positive5..8',
    limitations='No attribution to individual changes vs v1; MPS cross-hardware bitwise reproducibility not guaranteed. Validation is repeatedly observed development data.')
NAMES=('R18-Base-v2','R18-Fusion-v2')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def jsonwrite(p,obj):
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(obj,indent=2)+'\n');t.replace(p)
def checkpoint(p,obj):
    t=p.with_suffix('.tmp');torch.save(obj,t);t.replace(p)
def pad(a,fill=255):
    h,w=a.shape;assert max(h,w)<=320
    c=np.full((320,320),fill,a.dtype);y=(320-h)//2;x=(320-w)//2;c[y:y+h,x:x+w]=a;return c

def augment(a,support,seed):
    rng=np.random.default_rng(seed);a=pad(a);mask=pad(support.astype(np.uint8),0);den=int(mask.sum());assert den>0
    transformed=a.copy();keep=mask.copy();geometry=dict(angle=0.,dx=0.,dy=0.,retained=1.,identity_fallback=True)
    cfg=CONFIG['augmentation']
    for _ in range(cfg['max_geometry_trials']):
        angle=float(rng.uniform(-10,10));dx,dy=map(float,rng.uniform(-8,8,2));mat=cv2.getRotationMatrix2D((159.5,159.5),angle,1);mat[:,2]+=[dx,dy]
        candidate=cv2.warpAffine(mask,mat,(320,320),flags=cv2.INTER_NEAREST,borderValue=0);fraction=float(candidate.sum()/den)
        if fraction>=.95:
            transformed=cv2.warpAffine(a,mat,(320,320),flags=cv2.INTER_LINEAR,borderValue=255);keep=candidate
            geometry=dict(angle=angle,dx=dx,dy=dy,retained=fraction,identity_fallback=False);break
    contrast=float(rng.uniform(.9,1.1));gamma=float(rng.uniform(.95,1.05));brightness=float(rng.uniform(-5,5))
    pixels=np.clip(((transformed.astype(np.float32)/255)**gamma*255-127.5)*contrast+127.5+brightness,0,255).astype(np.uint8)
    pixels[keep==0]=255
    return pixels,dict(**geometry,contrast=contrast,gamma=gamma,brightness=brightness)
def as_tensor(a):return torch.from_numpy(pad(a).copy()).float().unsqueeze(0)/127.5-1





# Support module: historical standalone execution intentionally disabled.
