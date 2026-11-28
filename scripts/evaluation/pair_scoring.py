"""Shared runtime support retained for the Ferrara-v2 workflow; no standalone experiment."""
"""Validation exploration using frozen MCC and neural score caches."""
import json
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/secondo_parere_mcc_validation_v1"




def pair_scores(x, i, j, harmonic=False):
    scores = np.zeros(len(i)) if harmonic else np.full(len(i), -np.inf)
    for a, b in x.reshape(-1, 2, 20):
        for left, right in ((i, j), (j, i)):
            u, v = a[left], b[right]
            candidate = np.divide(2*u*v, u+v, out=np.zeros_like(u), where=u+v>0) if harmonic else u+v
            scores = np.maximum(scores, candidate)
    return scores






# Support module: historical standalone execution intentionally disabled.
