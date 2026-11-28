"""Compute NBIS/MCC query matrices for the corrected generator only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[1]))
from repository_paths import Path
from _bootstrap import ROOT, activate
activate(ROOT/'scripts/evaluation')
import ferrara_network_fusion as c
SPLIT=None

def setup(split):
 t=c.transfer;t.BASE=c.BASE[split];t.SOURCE=c.GEN[split];t.OUT=(c.OUT/'geometry/validation' if split=='validation' else ROOT/'outputs/ferrara_transfer_v2');(t.OUT/'native').mkdir(parents=True,exist_ok=True);t.worker_setup()
def task(row):return c.transfer.native(row)
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--split',choices=['validation','test'],required=True);p.add_argument('--workers',type=int,default=2);p.add_argument('--limit',type=int,help='Preflight only; remaining queries still required for full evaluation');a=p.parse_args()
 if not 1<=a.workers<=4:p.error('workers must be1..4')
 rows=c.rows(a.split);rows=rows[:a.limit] if a.limit else rows
 with ProcessPoolExecutor(max_workers=a.workers,initializer=setup,initargs=(a.split,)) as pool:
  for i,_ in enumerate(pool.map(task,rows),1):
   if i%20==0 or i==len(rows):print(a.split,i,'/',len(rows),flush=True)
if __name__=='__main__':main()
