"""Launch the local demo after privately importing assets or generating them."""
import argparse, subprocess, sys
from _bootstrap import ROOT
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--open',action='store_true');p.add_argument('--port',type=int,default=8765);a=p.parse_args()
required=['demo/data/library_v2.json','demo/data/identity_map.json','outputs/networks/ferrara_v2_continuation/DualeOverlap/best.pt','outputs/networks/ferrara_v2_continuation/Frammenti/best.pt','outputs/detector_crop_v1/crop/best.pt','outputs/final_test_v1/nbis/protocol.json']
missing=[r for r in required if not (ROOT/r).is_file()]
if missing:
 print('Private demo assets are not bundled. Missing:\n'+'\n'.join(missing)+'\nSee docs/ASSETS.md. No generation or training has been started.');raise SystemExit(2)
(ROOT/'demo/session/uploads').mkdir(parents=True,exist_ok=True)
args=[sys.executable,'-u',str(ROOT/'demo/server.py'),'--port',str(a.port)]+(['--open'] if a.open else [])
raise SystemExit(subprocess.call(args,cwd=ROOT))
