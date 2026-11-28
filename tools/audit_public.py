"""Fail if biometric/binary/credential-like artifacts appear in the public tree."""
import json, re
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[1]))
from repository_paths import Path
from _bootstrap import ROOT
FORBIDDEN={'.pt','.pth','.ckpt','.onnx','.npz','.npy','.xyt','.pkl','.pickle','.whl','.zip','.tif','.tiff','.png','.jpg','.jpeg','.bmp','.pdf','.dylib','.so','.dll','.exe'}
PRIVATE=('data/','outputs/','weights/','assets/','scripts/third_party/','demo/data/','demo/test_set/','demo/examples/','demo/session/')
def main():
 errors=[];count=0;total=0
 for p in ROOT.rglob('*'):
  if not p.is_file() or any(x in p.parts for x in ['.git','__pycache__','.venv']):continue
  rel=str(p.relative_to(ROOT));count+=1;total+=p.stat().st_size
  if p.suffix.lower() in FORBIDDEN or rel.startswith(PRIVATE):errors.append('Private/binary artifact: '+rel)
  if p.name.startswith('.env') or p.name in ['id_rsa','id_ed25519']:errors.append('Potential credential file: '+rel)
  if p.stat().st_size>10*1024*1024:errors.append('Unexpected large file: '+rel)
  if p.suffix in ['.py','.json','.toml','.md','.csv','.command']:
   text=p.read_text(errors='replace')
   if rel!='tools/audit_public.py' and re.search(r'/Users/[^/\s]+/|/opt/anaconda3/envs/',text):errors.append('Machine-specific path: '+rel)
   if re.search(r'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{30,}',text):errors.append('Potential secret: '+rel)
 result=dict(files_checked=count,total_bytes=total,errors=errors,scope='Conservative artifact/path/secret-pattern scan; not a legal review or proof that no confidential content exists.')
 print(json.dumps(result,indent=2));return int(bool(errors))
if __name__=='__main__':raise SystemExit(main())
