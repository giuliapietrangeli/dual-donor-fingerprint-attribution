"""Import maintained stages in separate processes, without running their entry points."""
import concurrent.futures, json, os, subprocess, sys
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[1]))
from repository_paths import Path
from _bootstrap import ROOT
from run_stage import STAGES
CODE='''import sys,runpy
from pathlib import Path
r=Path(sys.argv[1]);p=r/'scripts'/sys.argv[2]
sys.path[:0]=[str(p.parent)]+[str(d) for d in (r/'scripts').iterdir() if d.is_dir() and d.name!='third_party']
runpy.run_path(str(p),run_name='_source_import_check_')
'''
def check(file):
 env=os.environ.copy();env['PYTHONDONTWRITEBYTECODE']='1';env['OMP_NUM_THREADS']='1';env['OPENBLAS_NUM_THREADS']='1';env.setdefault('MPLCONFIGDIR',str(Path(__import__('tempfile').gettempdir())/'chimera-lab-matplotlib'))
 try:
  x=subprocess.run([sys.executable,'-c',CODE,str(ROOT),file],capture_output=True,text=True,timeout=90,env=env)
  return dict(file='scripts/'+file,ok=x.returncode==0,error=x.stderr[-3500:] if x.returncode else '')
 except subprocess.TimeoutExpired:return dict(file=file,ok=False,error='Import timed out')
def main():
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:results=list(pool.map(check,sorted(set(STAGES.values()))))
 print(json.dumps(results,indent=2));(ROOT/'configs/import_checks.json').write_text(json.dumps(results,indent=2)+'\n')
 return int(any(not r['ok'] for r in results))
if __name__=='__main__':raise SystemExit(main())
