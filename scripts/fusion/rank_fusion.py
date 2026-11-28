"""Shared runtime support retained for the Ferrara-v2 workflow; no standalone experiment."""
"""Prespecified equal/weighted reciprocal-rank fusion, cached validation only."""
import argparse, json, hashlib, itertools, time
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'outputs/validation_a_v1';DEEP=ROOT/'outputs/networks/duali_6000/DualeOverlap';OUT=ROOT/'outputs/fusion/rank_v1'
CONFIG=dict(reciprocal_rank_constant=60,weights={'pari':[.5,.5],'nbis_prioritario':[.75,.25]},ranks=[1,3,5],missing_candidate='zero contribution, not last place',tie_tolerance=1e-12,rank_ties='worst rank within1e-12 native or1e-7 neural',scope='Fixed weights before outcomes; no parameter sweep, training, test or score-scale summation. Selected neural checkpoint from previous validation only.')
def ordered_ranks(items,tol):
 items=sorted(items,key=lambda x:(-x[1],x[0]));ranks={};start=0
 while start<len(items):
  end=start+1
  while end<len(items) and abs(items[end][1]-items[start][1])<=tol:end+=1
  for pair,score in items[start:end]:ranks[pair]=end
  start=end
 return ranks

# Support module: historical standalone execution intentionally disabled.

def evaluate(items,target,tol=1e-12):
 ordered=sorted(items,key=lambda x:(-x[1],x[0]));prediction=None if not ordered or (len(ordered)>1 and abs(ordered[0][1]-ordered[1][1])<=tol) else list(ordered[0][0]);ranks=ordered_ranks(items,tol)
 return dict(predicted=prediction,correct=prediction==list(target),true_pair_rank=ranks.get(target),top5=[dict(pair=list(p),score=float(s)) for p,s in ordered[:5]])


def fuse(nr,dr,weight):return {p:(weight[0]/(60+nr[p]) if p in nr else 0)+(weight[1]/(60+dr[p]) if p in dr else 0) for p in set(nr)|set(dr)}

