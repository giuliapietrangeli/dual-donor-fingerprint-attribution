"""Install privately obtained main-dataset inputs and build frozen gallery templates."""
import argparse, csv, hashlib, json, shutil, subprocess, sys
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[1]))
from repository_paths import Path
from _bootstrap import ROOT, activate
activate(ROOT/'scripts/generation')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2)+'\n')
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fvc2002',type=Path,required=True,help='Directory containing original DB1_A TIFF files');p.add_argument('--nbis-bin',type=Path,required=True);p.add_argument('--mcc-wheel',type=Path,help='Optional afis1.2.5 wheel; pure Python MCC module is read from this archive');p.add_argument('--gallery',action='store_true',help='Run MINDTCT on the validation/test gallery references');a=p.parse_args()
 metadata=ROOT/'configs/protocol_a_v1';rows=list(csv.DictReader((metadata/'images.csv').open()));files={f.name.lower():f for f in a.fvc2002.rglob('*') if f.is_file()};missing=[]
 for row in rows:
  src=files.get(Path(row['path']).name.lower())
  if src is None:missing.append(row['path']);continue
  if sha(src)!=row['sha256']:raise SystemExit('Dataset bytes differ from frozen manifest: '+str(src))
 if missing:raise SystemExit('Missing original files (first10): '+str(missing[:10]))
 for row in rows:
  dest=ROOT/row['path'];dest.parent.mkdir(parents=True,exist_ok=True)
  if not dest.exists():shutil.copy2(files[Path(row['path']).name.lower()],dest)
  if sha(dest)!=row['sha256']:raise SystemExit('Existing dataset file differs: '+str(dest))
 target=ROOT/'data/protocol_a_v1';target.mkdir(parents=True,exist_ok=True)
 for f in metadata.iterdir():shutil.copy2(f,target/f.name)
 for name in ['mindtct','bozorth3']:
  source=a.nbis_bin/name
  if not source.is_file():raise SystemExit('Missing NBIS binary: '+str(source))
  dest=ROOT/'scripts/third_party/nbis/bin'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest);dest.chmod(dest.stat().st_mode|0o111)
 if a.mcc_wheel:
  from zipfile import ZipFile
  with ZipFile(a.mcc_wheel) as z:
   if 'afis/algorithms/mcc.py' not in z.namelist():raise SystemExit('Not a compatible afis wheel')
  dest=ROOT/'scripts/third_party/mcc/afis-1.2.5-py3-none-macosx_11_0_arm64.whl';dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(a.mcc_wheel,dest)
 # Paths named v1 below are compatibility protocol locations, not old-generator results.
 gallery=list(csv.DictReader((target/'gallery.csv').open()));queries=list(csv.DictReader((target/'query.csv').open()));plans=list(csv.DictReader((target/'pair_plan.csv').open()))
 from PIL import Image
 import numpy as np
 from nbis_support import read_xyt, retain
 for split,base in [('validation','outputs/validation_a_v1'),('test','outputs/final_test_v1/nbis')]:
  refs=[dict(r,finger=int(r['finger']),scan=int(r['scan'])) for r in gallery if r['split']==split];refs.sort(key=lambda r:(r['finger'],r['scan']))
  write(ROOT/base/'protocol.json',dict(split=split,fingers=sorted({r['finger'] for r in refs}),gallery_records=refs,query_records=[r for r in queries if r['split']==split],plans=[r for r in plans if r['split']==split],hashes={str(Path(r['path'])):r['sha256'] for r in refs},policy='Release gallery-only bootstrap. No old-generator queries are produced.'))
  if a.gallery:
   for r in refs:
    folder=ROOT/base/'gallery';folder.mkdir(parents=True,exist_ok=True);dest=folder/f'ref_{r["finger"]}_{r["scan"]}.xyt'
    if dest.exists():continue
    raw=ROOT/base/'raw_gallery'/dest.stem;raw.parent.mkdir(exist_ok=True)
    subprocess.run([str(ROOT/'scripts/third_party/nbis/bin/mindtct'),'-m1',str(ROOT/r['path']),str(raw)],check=True,capture_output=True)
    with Image.open(ROOT/r['path']) as im:w,h=im.size
    pts=retain(read_xyt(raw.with_suffix('.xyt')),w,h,frame=True);dest.write_text(''.join(' '.join(map(str,x))+'\n' for x in pts))
 # Freeze generator code in this checkout, not hashes from a different workspace.
 import ferrara_image_v2 as gen
 code=[Path(gen.__file__),Path(gen.orientations.__code__.co_filename)]
 write(ROOT/'outputs/ferrara_comparison_v2/protocol.json',dict(parameters=gen.PARAMETERS,hashes={str(x.relative_to(ROOT)):sha(x) for x in code},scope='Release bootstrap for corrected generator only. No v1 experiment.'))
 for relative in ['outputs/open_set_mix_validation_v1/protocol.json','outputs/open_set_ferrara_test_v1/test_groups.json']:
  source=ROOT/'configs/frozen'/relative
  if source.exists():write(ROOT/relative,json.loads(source.read_text()))
 print('Main dataset verified; metadata and gallery protocol prepared. No generation or training started.')
if __name__=='__main__':main()
