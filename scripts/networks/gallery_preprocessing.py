"""Shared runtime support retained for the Ferrara-v2 workflow; no standalone experiment."""
"""Open-set and 1:1 benchmarking for the frozen new models."""
import json
import sys
from itertools import combinations
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path

import cv2
import numpy as np
from PIL import Image
import torch

import identifier_factory as models
import training_support as v2
from fingerprint_preprocessing import prepare

ROOT = v2.ROOT
sys.path.insert(0, str(ROOT / "scripts/open_set"))
sys.path.insert(0, str(ROOT / 'scripts/verification'))

OUT = ROOT / "outputs/benchmark_esteso_v1"
ARMS = ("ResNet34", "Frammenti")
BASES = {"validation": v2.VAL, "test": ROOT / 'outputs/final_test_v1/nbis'}


def intact_tensor(row):
    path = ROOT / row["path"]
    assert v2.sha(path) == row["sha256"]
    with Image.open(path) as image:
        raw = np.array(image.convert("L"))
    try:
        pixels = prepare(raw)[0].astype(np.uint8)
    except ValueError:
        h, w = raw.shape
        pixels = cv2.resize(raw, (round(w * 320/max(h,w)), round(h * 320/max(h,w))),
                            interpolation=cv2.INTER_AREA)
    return v2.as_tensor(pixels)









# Support module: historical standalone execution intentionally disabled.
