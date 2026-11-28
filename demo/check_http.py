"""API checks for demo v2; requires its local server on port8765."""
import urllib.request, urllib.error, json, base64, io, zipfile
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[1]))
from repository_paths import Path
from PIL import Image
URL='http://127.0.0.1:8765';D=Path(__file__).resolve().parent

def get(path):return urllib.request.urlopen(URL+path).read()
def post(path,data):
 req=urllib.request.Request(URL+path,json.dumps(data).encode(),{'Content-Type':'application/json'})
 return json.load(urllib.request.urlopen(req))
def main():
 init=json.loads(get('/api/init'));assert init['version']==2 and init['fingers']==list(range(1,21)) and len(init['library'])==1648
 sample=json.loads(get('/api/sample/C0010'));assert len(sample['sources'])==2 and len(sample['references'])>=7
 for method in ('mcc','dual','fragments'):
  r=post('/api/analyze',dict(id='C0010',mode='recognize',method=method,protocol='closed'));assert set(r['names'])=={1,11}
  for turn in range(5):
   r=post('/api/analyze',dict(id='C0010',mode='recognize',method=method,protocol='open',turn=turn));assert set(r['names'])==({1,11}&set(r['enrolled']))
  for scenario,claims in [('single',[1]),('double',[1,11]),('pair',[1,11])]:
   r=post('/api/analyze',dict(id='C0010',mode='verify',method=method,scenario=scenario,claims=claims));assert r['all_accepted']
 raw=(D/'test_set/chimeras/C0010.png').read_bytes()
 for fmt in ('PNG','TIFF'):
  buf=io.BytesIO();Image.open(io.BytesIO(raw)).save(buf,format=fmt)
  up=post('/api/upload',dict(name='renamed.'+fmt.lower(),data=base64.b64encode(buf.getvalue()).decode()));assert up['canonical_id']=='C0010' and up['recognition_available']
 for token in ('A01_01','R01_05'):
  row=json.loads(get('/api/sample/'+token));assert row['identity']==1
  registry=json.loads((D/'data/library_v2.json').read_text());data=(D/registry[token]['file']).read_bytes()
  up=post('/api/upload',dict(name='reference.png',data=base64.b64encode(data).decode()));assert up['identity']==1 and not up['recognition_available']
 z=zipfile.ZipFile(io.BytesIO(get('/api/bundle/C0010')));assert len([n for n in z.namelist() if '/donor_sources/' in n])==2 and len([n for n in z.namelist() if '/gallery_references/' in n])>=7
 for variant in ('crop','baseline'):
  for token in ('C0010','A01_01'):
   r=post('/api/analyze',dict(id=token,mode='detect',detector=variant));assert r['valid'] and r['origin']=='live'
 buf=io.BytesIO();Image.new('L',(320,320),255).save(buf,format='PNG');up=post('/api/upload',dict(name='blank.png',data=base64.b64encode(buf.getvalue()).decode()));assert not up['known']
 assert not post('/api/analyze',dict(id=up['id'],mode='detect'))['valid']
 for body in [dict(id=up['id'],mode='recognize'),dict(id='C0010',mode='verify',claims=[1,21]),dict(id='C0010',mode='verify',claims=[1,1])]:
  try:post('/api/analyze',body)
  except urllib.error.HTTPError as e:assert e.code==400
  else:raise AssertionError('Unsupported input must be refused')
 result=dict(version=2,full_library=True,all_methods_and_rounds=True,positive_claims=True,aliases=True,png_tiff_uploads=True,original_reference_uploads=True,donor_bundle=True,both_live_detectors=True,unsupported_inputs_refused=True)
 (D/'data/verifica_http_v2.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
