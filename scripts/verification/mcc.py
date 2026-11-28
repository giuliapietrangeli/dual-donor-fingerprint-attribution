"""Shared runtime support retained for the Ferrara-v2 workflow; no standalone experiment."""
"""MCC comparison-level verification, with calibration on intact validation comparisons."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/evaluation'))
import mcc_matching as matcher
from geometry_paths import retain

OUT = ROOT / 'outputs/mcc_identity_verification_v1'














# Support module: historical standalone execution intentionally disabled.
