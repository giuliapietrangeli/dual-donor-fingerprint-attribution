"""Shared runtime support retained for the Ferrara-v2 workflow; no standalone experiment."""
"""User-launched closed-set experiments on training and validation only."""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet34

import dual_overlap as dual
import training_support as v2
from rank_fusion import evaluate, fuse, ordered_ranks

OUT = v2.ROOT / 'outputs/networks/confronto_closed_v1'




def build_model(arm):
    model = dual.Dual()
    if arm == "ResNet34":
        backbone = resnet34(weights=None)
        backbone.conv1 = nn.Conv2d(1, 64, 7, stride=2, padding=3, bias=False)
        model.backbone = nn.Sequential(*list(backbone.children())[:-2])
    return model


















# Support module: historical standalone execution intentionally disabled.
