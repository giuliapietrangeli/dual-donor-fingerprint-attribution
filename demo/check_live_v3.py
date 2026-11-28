"""Compare fresh query scores/decisions with benchmark replay through local API."""
import json, urllib.request
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[1]))
from repository_paths import Path
D=Path(__file__).resolve().parent
def post(data):
 req=urllib.request.Request('http://127.0.0.1:8765/api/analyze',json.dumps(data).encode(),{'Content-Type':'application/json'})
 return json.load(urllib.request.urlopen(req,timeout=300))
checks=[]
for mode,extra in [('recognize',dict(protocol='closed')),('recognize',dict(protocol='open',turn=2)),('verify',dict(scenario='pair',claims=[2,7]))]:
 args=dict(id='C0025',mode=mode,method='dual',**extra);a=post(dict(args,execution='cached'));b=post(dict(args,execution='live'))
 assert b['origin']=='live' and not b['timing']['query_scores_reused']
 assert a.get('names')==b.get('names')
 if mode=='verify':assert a['all_accepted']==b['all_accepted'] and abs(a['checks'][0]['score']-b['checks'][0]['score'])<1e-4
 checks.append(dict(mode=mode,configuration=extra,timing=b['timing'],same_decision=True));print(checks[-1],flush=True)
(D/'data/live_http_v3.json').write_text(json.dumps(checks,indent=2)+'\n')
