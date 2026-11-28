"""Shared runtime support retained for the Ferrara-v2 workflow; no standalone experiment."""
"""Deterministic CPU sanity experiment, not a validation benchmark or full training."""
import os
os.environ['OMP_NUM_THREADS']='4';os.environ['MKL_NUM_THREADS']='4'
import argparse, csv, hashlib, json, random, time, platform, sys
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
import numpy as np
import cv2
from PIL import Image
import torch, torchvision
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/generation'))
from fingerprint_preprocessing import prepare
SEED=42
CONFIG=dict(seed=SEED,stage='training_only_fixed_batch_sanity',device='cpu',threads=4,steps=40,batch_triplets=16,learning_rate=1e-4,weight_decay=1e-4,margin=.2,input_size=320,embedding=128,minimum_pure_pixels=8000,minimum_visible_pixels=4000,augmentation=False,
 policy='8 train fingers,2 triplets each, side-A pure masks; Base uses authentic masked anchors, Fusion replaces one anchor per finger with corresponding pure fusion contribution. Same positive/negative photographs, initial weights and updates. Positive from a different acquisition. Fixed batch overfit test only; full-training sampling and duration not fixed.')
def model():
    m=torchvision.models.resnet18(weights=None)
    m.conv1=nn.Conv2d(1,64,7,stride=2,padding=3,bias=False)
    m.fc=nn.Linear(m.fc.in_features,128)
    return m

# Support module: historical standalone execution intentionally disabled.
