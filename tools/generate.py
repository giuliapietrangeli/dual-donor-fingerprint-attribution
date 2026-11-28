"""Generate only the maintained Ferrara-v2 images; all attempts/failures retained."""
import argparse, csv, json, hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[1]))
from repository_paths import Path
from _bootstrap import ROOT, activate
activate(ROOT/'scripts/generation')
import generate_ferrara_train_validation as g

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--split',choices=['train','validation','test','all'],required=True);p.add_argument('--workers',type=int,default=2);p.add_argument('--check',action='store_true',help='One pair per split, stored separately from full generation');a=p.parse_args()
 if not 1<=a.workers<=4:p.error('workers must be1..4')
 rows=list(csv.DictReader((ROOT/'data/protocol_a_v1/pair_plan.csv').open()));splits=['train','validation','test'] if a.split=='all' else [a.split]
 for split in splits:
  records=[r for r in rows if r['split']==split];out=(ROOT/'outputs/generation/ferrara_test_fvc2002_v2' if split=='test' else g.OUT/split)
  if a.check:out=ROOT/'outputs/release_preflight'/split;records=records[:1]
  for name in ['cases','images','annotations']:(out/name).mkdir(parents=True,exist_ok=True)
  with ProcessPoolExecutor(max_workers=a.workers,initializer=g.initialize) as pool:
   results=[]
   for offset in range(0,len(records),16):
    results.extend(pool.map(g.generate_case,[(r,str(out)) for r in records[offset:offset+16]]));print(split,len(results),'/',len(records),flush=True)
  g.write(out/'manifest.json',results)
  print(split,'generated',sum(r['status']=='generated' for r in results),'failed',sum(r['status']!='generated' for r in results),flush=True)
 if not a.check:
  # Training loaders require the generation run metadata, not another generator's results.
  g.OUT.mkdir(parents=True,exist_ok=True);g.write(g.OUT/'protocol.json',dict(generator=g.generator.PARAMETERS,scope='Release regeneration; all source splits from frozen manifests; failures retained.',hashes={str(Path(g.__file__).relative_to(ROOT)):g.sha(Path(g.__file__))}))
if __name__=='__main__':main()
