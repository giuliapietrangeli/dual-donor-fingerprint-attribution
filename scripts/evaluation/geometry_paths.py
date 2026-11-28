"""Compatibility exports for the retained geometric pipeline; no old generator runner."""
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
from nbis_support import read_xyt, retain
ROOT=Path(__file__).resolve().parents[2]
BIN=ROOT/'scripts/third_party/nbis/bin'
