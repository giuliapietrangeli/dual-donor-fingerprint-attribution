"""Check source integrity and report external prerequisites without training/inference."""
import ast, hashlib, importlib.util, json, sys
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[1]))
from repository_paths import Path
from _bootstrap import ROOT

def main():
 errors=[];files=list((ROOT/'scripts').rglob('*.py'))+list((ROOT/'demo').glob('*.py'))+list((ROOT/'tools').glob('*.py'))
 for f in files:
  try:compile(f.read_text(),str(f),'exec')
  except Exception as e:errors.append(str(f.relative_to(ROOT))+': '+str(e))
 manifest=json.loads((ROOT/'configs/release_manifest.json').read_text())
 for row in manifest:
  p=ROOT/row['file']
  if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=row['sha256']:errors.append('Release file changed/missing: '+row['file'])
 dependencies={name:importlib.util.find_spec(name) is not None for name in ['numpy','cv2','PIL','scipy','sklearn','matplotlib','torch','torchvision','yaml']}
 assets={name:(ROOT/path).exists() for name,path in {'main_dataset':'data/originals/FVC2002/Dbs/Db1_a','mindtct':'scripts/third_party/nbis/bin/mindtct','bozorth3':'scripts/third_party/nbis/bin/bozorth3','mcc_wheel':'scripts/third_party/mcc/afis-1.2.5-py3-none-macosx_11_0_arm64.whl','identifier_weights':'outputs/networks/ferrara_v2_continuation/DualeOverlap/best.pt','detector_weights':'outputs/detector_crop_v1/crop/best.pt','demo_registry':'demo/data/library_v2.json'}.items()}
 print(json.dumps(dict(source_files_checked=len(files),source_errors=errors,python_dependencies=dependencies,private_assets=assets,note='Missing private assets are expected in a public source-only checkout. No training or evaluation was started.'),indent=2))
 return 1 if errors else 0
if __name__=='__main__':raise SystemExit(main())
