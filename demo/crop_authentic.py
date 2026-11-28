"""Idempotently trim ONLY demo authentic copies; preserve scientific originals."""
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[1]))
from repository_paths import Path
import json
from PIL import Image
import engine as m
D=Path(__file__).resolve().parent

def main():
 reg=m.READ(D/'data/library_v2.json');index=m.READ(D/'data/image_index.json');changed=[]
 for r in reg.values():
  if r.get('role')!='authentic':continue
  p=D/r['file']
  if not r.get('display_crop_right'):
   with Image.open(p) as im:
    raw=im.convert('L');size=raw.size;index[m.pixel_key(raw)]=dict(r);trim=raw.crop((0,0,raw.width-3,raw.height));trim.save(p)
   r.update(display_crop_right=3,original_size=list(size))
  with Image.open(p) as im:index[m.pixel_key(im)]=dict(r)
  changed.append(r['id'])
 (D/'data/library_v2.json').write_text(json.dumps(reg,indent=2)+'\n');(D/'data/image_index.json').write_text(json.dumps(index,indent=2)+'\n')
 (D/'data/authentic_crop_manifest.json').write_text(json.dumps(dict(policy='Demo authentic copies only; last3 columns removed. Original project files unchanged. Both original and cropped pixels remain recognized on upload.',count=len(changed),ids=changed),indent=2)+'\n');print('Demo authentic copies:',len(changed))
if __name__=='__main__':main()
