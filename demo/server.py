"""Local English demo, complete test-set library and display-only identity aliases."""
import argparse, base64, io, json, threading, uuid, webbrowser, zipfile
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[1]))
from repository_paths import Path
from urllib.parse import urlparse, unquote
from PIL import Image, UnidentifiedImageError
import engine as m
import catalog as library
D=Path(__file__).resolve().parent;UPLOADS={};LOCK=threading.Lock()

def item(token):
 row=library.registry().get(token)
 if row:return dict(row,path=D/row['file'])
 # Retain compatibility with the first draft's saved files/links.
 if token.startswith('esempio_'):
  row=next((r for r in m.READ(D/'data/examples.json') if r['id']==token),None)
  if row:return dict(row,path=D/'examples'/row['file'])
 with LOCK:row=UPLOADS.get(token)
 if not row:raise ValueError('Choose or upload an image first.')
 return row

def png(path,thumb=False,display_trim=False):
 with Image.open(path) as im:
  image=im.convert('L')
  # Preview only: original files, inference and bundle pixels are unchanged.
  if display_trim and image.width==388:image=image.crop((0,0,image.width-3,image.height))
  if thumb:image.thumbnail((220,220))
  buf=io.BytesIO();image.save(buf,format='PNG');return buf.getvalue()

def outward(value,key=None):
 if key in ('names','pair','enrolled','excluded','source_names'):return [library.did(x) for x in value]
 if key=='finger':return library.did(value)
 if isinstance(value,dict):return {k:outward(v,k) for k,v in value.items()}
 if isinstance(value,list):return [outward(v) for v in value]
 return value

def decorate(result):
 result=outward(result)
 result['method']=result.get('method','').replace('MCC regionale','Regional MCC').replace('Frammenti','Fragment network')
 return result

def bundle(row):
 if not row.get('qid'):raise ValueError('A donor bundle is available for chimera samples.')
 original=m.catalog()[0][row['qid']];identities=sorted([int(original['finger_a']),int(original['finger_b'])]);scan=int(original['scan']);token=row.get('canonical_id',row['id']);buf=io.BytesIO()
 with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
  z.writestr(f'{token}/query.png',png(row['path']))
  for f in identities:
   alias=library.did(f);src=item(f'A{alias:02d}_{scan:02d}');z.writestr(f'{token}/donor_sources/ID{alias:02d}_source_{scan}.png',png(src['path']))
   for ref in library.registry().values():
    if ref.get('finger')==f and ref.get('role')=='reference':z.writestr(f'{token}/gallery_references/ID{alias:02d}_reference_{ref["scan"]}.png',(D/ref['file']).read_bytes())
  z.writestr(f'{token}/README.txt','GUIDED DEMO BUNDLE\n\nQuery plus its two donor source images and active gallery references.\nSource acquisitions1–4 generated the chimera; reference acquisitions5–8 were used for matching.\nDemo IDs are aliases only. Donor annotations are ground truth for demonstration, not inputs to identification.\n')
 return buf.getvalue()
class Handler(BaseHTTPRequestHandler):
 def log_message(self,fmt,*args):pass
 def send(self,status,data,mime='application/json; charset=utf-8',filename=None):
  if isinstance(data,(dict,list)):data=json.dumps(data,ensure_ascii=False,allow_nan=False).encode()
  elif isinstance(data,str):data=data.encode()
  self.send_response(status);self.send_header('Content-Type',mime);self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-store')
  if filename:self.send_header('Content-Disposition',f'attachment; filename="{filename}"')
  self.end_headers();self.wfile.write(data)
 def do_GET(self):
  try:
   parsed=urlparse(self.path);p=unquote(parsed.path)
   if p in ('/','/app.js','/style.css'):
    file=D/'web'/('index.html' if p=='/' else p[1:]);return self.send(200,file.read_bytes(),'text/html; charset=utf-8' if p=='/' else 'application/javascript; charset=utf-8' if p.endswith('.js') else 'text/css; charset=utf-8')
   if p=='/api/init':
    _,proto,groups=m.catalog();guide=m.READ(D/'data/guide_v2.json');identities=[]
    for alias in range(1,21):identities.append(dict(id=alias,label=f'ID {alias:02d}',sources=[r['id'] for r in library.registry().values() if r.get('finger')==library.real(alias) and r['role']=='authentic'],references=[r['id'] for r in library.registry().values() if r.get('finger')==library.real(alias) and r['role']=='reference']))
    return self.send(200,dict(version=2,fingers=list(range(1,21)),identities=identities,groups=[[library.did(f) for f in g] for g in groups],library=[library.public(r)|dict(featured=r.get('featured')) for r in library.registry().values()],featured={k:guide[k] for k in ['recommended','mixed','challenging']},guide_note=guide['checks'],formats=['PNG','TIFF','JPEG','BMP']))
   if p.startswith('/api/image/'):
    row=item(p.rsplit('/',1)[1]);return self.send(200,png(row['path'],thumb=parsed.query=='thumb=1',display_trim=row.get('kind')=='natural'),'image/png')
   if p.startswith('/api/gallery/'):
    f=library.real(p.rsplit('/',1)[1]);_,proto,_=m.catalog();g=next((r for r in proto['gallery_records'] if r['finger']==f),None)
    if not g:raise ValueError('Identity not found.')
    return self.send(200,png(m.ROOT/g['path'],thumb=parsed.query=='thumb=1'),'image/png')
   if p.startswith('/api/sample/'):
    row=item(p.rsplit('/',1)[1]);pub=library.public(row)
    if row.get('qid'):
     a=m.catalog()[0][row['qid']];pub['sources']=[f'A{library.did(a["finger_"+side]):02d}_{int(a["scan"]):02d}' for side in ('a','b')];pub['references']=[r['id'] for r in library.registry().values() if r['role']=='reference' and int(r['finger']) in (int(a['finger_a']),int(a['finger_b']))]
    return self.send(200,pub)
   if p.startswith('/api/bundle/'):
    row=item(p.rsplit('/',1)[1]);return self.send(200,bundle(row),'application/zip',filename=f'{row.get("canonical_id",row["id"])}_donor_bundle.zip')
   return self.send(404,dict(error='Page not found.'))
  except (ValueError,KeyError,StopIteration) as e:return self.send(400,dict(error=str(e)))
  except Exception as e:
   import traceback;traceback.print_exc();return self.send(500,dict(error='Unable to open this resource: '+str(e)))
 def do_POST(self):
  try:
   length=int(self.headers.get('Content-Length','0'))
   if length<1 or length>30*1024*1024:raise ValueError('Upload an image smaller than20MB.')
   body=json.loads(self.rfile.read(length));p=urlparse(self.path).path
   if p=='/api/upload':
    name=Path(str(body.get('name','image'))).name;raw=base64.b64decode(body['data'],validate=True)
    with Image.open(io.BytesIO(raw)) as im:
     if im.width*im.height>12_000_000 or min(im.size)<32:raise ValueError('Use a single fingerprint image between32×32 pixels and12MP.')
     im=im.convert('L');key=m.pixel_key(im);known=m.READ(D/'data/image_index.json').get(key,{});token=uuid.uuid4().hex;dest=D/'session/uploads'/f'{token}.png';im.save(dest)
    row=dict(known,canonical_id=known.get('id'),id=token,path=dest,label=name,kind=known.get('kind','unknown'),qid=known.get('qid'),role=known.get('role','upload'))
    with LOCK:UPLOADS[token]=row
    return self.send(200,library.public(row)|dict(id=token,label=name,recognition_available=bool(row['qid']),known=bool(known),canonical_id=known.get('id')))
   row=item(str(body.get('id','')))
   if p=='/api/truth':
    q=row.get('qid')
    if q:
     original=m.catalog()[0][q];source_names=[int(original['finger_a']),int(original['finger_b'])];sources=[f'/api/image/A{library.did(f):02d}_{int(original["scan"]):02d}' for f in source_names]
     return self.send(200,outward(dict(kind='chimera',names=sorted(source_names),sources=sources,source_names=source_names)))
    if row['kind']=='natural':return self.send(200,outward(dict(kind='natural',names=[row['finger']])))
    return self.send(200,dict(kind='unknown',names=[],message='No ground-truth annotation is available for this new image.'))
   if p=='/api/analyze':
    mode=body.get('mode','recognize');method=body.get('method','dual')
    if method not in m.NAME:raise ValueError('Unknown method.')
    if mode=='detect':result=m.detect(row['path'],body.get('detector','crop'))
    else:
     execution=body.get('execution','cached')
     if execution not in ('cached','live'):raise ValueError('Unknown execution mode.')
     if execution=='cached' and not row.get('qid'):raise ValueError('Saved scores require a known test chimera. Choose live computation to analyze new image pixels.')
     token=None;timing=None
     if execution=='live':
      import live
      arrays,timing=live.compute(row['path']);token=m.LIVE_SCORES.set(arrays)
     try:
      q=row.get('qid') or next(iter(m.catalog()[0]))
      if mode=='recognize':result=m.identify(q,method,body.get('protocol','closed'),int(body.get('turn',0)))
      elif mode=='verify':result=m.verification(q,method,body.get('scenario','pair'),[library.real(f) for f in body.get('claims',[])])
      else:raise ValueError('Unknown mode.')
      if timing:
       result['origin']='live';result['timing']=timing;result['detail']='Fresh query extraction and matching against frozen gallery templates. Original validation thresholds and fusion rules are unchanged.'
     finally:
      if token is not None:m.LIVE_SCORES.reset(token)
    return self.send(200,decorate(result))
   return self.send(404,dict(error='Operation not found.'))
  except (ValueError,KeyError,UnidentifiedImageError,Image.DecompressionBombError) as e:return self.send(400,dict(error=str(e)))
  except Exception as e:
   import traceback;traceback.print_exc();return self.send(500,dict(error='Analysis interrupted: '+str(e)))
def main():
 p=argparse.ArgumentParser();p.add_argument('--open',action='store_true');p.add_argument('--port',type=int,default=8765);args=p.parse_args()
 if not (D/'data/library_v2.json').exists():library.build()
 try:server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
 except OSError:server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
 url=f'http://127.0.0.1:{server.server_port}';print('\nCHIMERA LAB - DEMO v0.3\n'+url+'\nKeep this Terminal open. Press Ctrl+C to stop.\n',flush=True)
 if args.open:threading.Timer(.6,lambda:webbrowser.open(url)).start()
 try:server.serve_forever()
 except KeyboardInterrupt:print('\nDemo stopped.')
 finally:server.server_close()
if __name__=='__main__':main()
