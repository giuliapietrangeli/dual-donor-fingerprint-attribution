"""Resolve only files inside this checkout; no dependency on the author's workspace."""
import sys
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[1]))
from repository_paths import Path
ROOT=Path(__file__).resolve().parents[1]
def activate(first=None):
 folders=[p for p in (ROOT/'scripts').iterdir() if p.is_dir() and p.name!='third_party']
 paths=([str(first)] if first else [])+[str(p) for p in folders]+[str(ROOT/'demo')]
 sys.path[:0]=paths
 return ROOT
