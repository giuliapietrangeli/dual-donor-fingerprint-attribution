"""Paired validation-only geometry stress pilot. Default generates/prepares; --run matches."""
import argparse, json, random, time, sys, hashlib
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageOps
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts'/p) for p in ('generation','networks','evaluation')]
import ferrara_network_fusion as closed
import ferrara_image_v2 as gen
import ferrara_training_v2 as train
from nbis_support import read_xyt, retain
from regional_hypotheses import hypotheses, CONFIG as GRID
OUT=ROOT/'outputs/pilota_offgrid_validation_v1'
SOURCE=ROOT/'outputs/generation/ferrara_train_validation_v2/validation'
VARIANTS=['originale','angolo_offgrid','decentrato','combinato']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def write(p,x):closed.transfer.write(p,x)
def setup():cv2.setNumThreads(1);closed.transfer.mcc.setup('validation')

def prepare():
 OUT.mkdir(exist_ok=True)
 for f in ('images','annotations','native','scores','cases'):(OUT/f).mkdir(exist_ok=True)
 rr=read(SOURCE/'manifest.json');ids=sorted({int(r['finger_a']) for r in rr});assert len(ids)==20
 rng=random.Random(20261120);cycle=ids.copy();rng.shuffle(cycle)
 lookup={(int(r['finger_a']),int(r['finger_b']),int(r['scan'])):r for r in rr}
 selected=[lookup[(a,cycle[(k+1)%20],rng.randrange(1,5))] for k,a in enumerate(cycle)]
 selections=read(closed.OUT/'validation_choices.json');entry=selections['MCC regionale + DualeOverlap'];config=entry['families'][entry['selected_family']]['config']
 deps=[Path(__file__),Path(gen.__file__),Path(train.__file__),Path(closed.__file__),Path(closed.transfer.__file__),Path(closed.transfer.mcc.__file__),Path(hypotheses.__code__.co_filename),SOURCE/'manifest.json',closed.OUT/'validation_choices.json',closed.NIGHT/'DualeOverlap/best.pt',closed.BASE['validation']/'protocol.json',closed.transfer.mcc.WHEEL]
 completed=read(closed.NIGHT/'completed.json')
 for row in selected:
  if row['status']=='generated':
   deps.extend([SOURCE/row['image'],closed.OUT/'geometry/validation/native'/(row['query_id']+'.npz'),ROOT/completed['DualeOverlap']['best_validation_folder']/'validation_scores'/(row['query_id']+'.npz')])
 hashes={str(p.relative_to(ROOT)):sha(p) for p in deps}
 gp=read(closed.BASE['validation']/'protocol.json')
 for g in gp['gallery_records']:
  p=closed.BASE['validation']/'gallery'/f'ref_{g["finger"]}_{g["scan"]}.xyt';hashes[str(p.relative_to(ROOT))]=sha(p)
 for row in selected:
  for k in ('source_a','source_b'):
   p=ROOT/row[k];hashes[str(p.relative_to(ROOT))]=sha(p)
 protocol=dict(seed=20261120,selection='Random cyclic order of20 validation fingers;20 distinct ordered pairs, every finger twice; random source scan1..4 fixed before outcomes. No success filtering.',sources=selected,variants=VARIANTS,offset_pixels=40,offset_sign='alternating +40/-40 by frozen pair order',angle='normal snapped to midpoint7.5+15k nearest baseline normal; convert between generator normal(sin phi,cos phi) and matcher(cos theta,sin theta)',geometry='same stored alignment, common mask, donor sign and60px linear blend; only line angle/position perturbed. No cut-score optimization after perturbation.',methods=['MCC globale','MCC regionale','MCC regionale + DualeOverlap'],fusion_config=config,matcher_grid=GRID,scope='validation-only exploratory stress test; closed-set gallery20, no training, test or optimization',hashes=hashes)
 closed.freeze(OUT/'protocol.json',protocol)
 records=[]
 for index,row in enumerate(selected):
  if row['status']!='generated':
   for variant in VARIANTS:records.append(dict(query_id=row['query_id']+'__'+variant,source_query_id=row['query_id'],variant=variant,status='shared_alignment_unavailable',reason='Original generator failed; no frozen alignment to perturb',finger_a=row['finger_a'],finger_b=row['finger_b']))
   continue
  a=np.asarray(Image.open(ROOT/row['source_a']).convert('L'),np.float32);b=np.asarray(Image.open(ROOT/row['source_b']).convert('L'),np.float32);info=row['generator_info'];matrix=np.asarray(info['transform']);b_aligned=cv2.warpAffine(b,matrix,a.shape[::-1],borderValue=255)
  _,ra=gen.orientations(a);tb,rb=gen.orientations(b);_,qb=gen.transport(tb,rb,matrix,a.shape);common=(ra>0)&(qb>0);cx,cy=info['center'];yy,xx=np.indices(a.shape);phi0=info['cut_degrees'];theta0=90-phi0;theta1=(np.floor(theta0/15)+.5)*15;phi1=90-theta1
  for variant in VARIANTS:
   phi=float(phi1 if variant in ('angolo_offgrid','combinato') else phi0);offset=float((40 if index%2==0 else -40) if variant in ('decentrato','combinato') else 0)
   angle=np.deg2rad(phi);normal=np.array([np.sin(angle),np.cos(angle)]);distance=(xx-cx)*normal[0]+(yy-cy)*normal[1]-offset;weight=np.clip(.5+distance/60,0,1);alpha=weight if info['positive_source']=='A' else 1-weight
   pixels=np.where(common,a*alpha+b_aligned*(1-alpha),255).round().astype('uint8');region=np.zeros(a.shape,np.uint8);region[common]=3;region[common&(alpha==1)]=1;region[common&(alpha==0)]=2
   q=row['query_id']+'__'+variant
   if variant=='originale':
    with Image.open(SOURCE/row['image']) as im:np.testing.assert_array_equal(pixels,np.asarray(im.convert('L')))
    assert sha(SOURCE/row['image'])==row['image_sha256']
   p=OUT/'images'/(q+'.png');Image.fromarray(pixels).save(p,dpi=(500,500));ann=OUT/'annotations'/(q+'.npz');np.savez_compressed(ann,region=region,alpha_a=np.where(common,alpha,0).astype('float32'))
   pure=[int((region==k).sum()) for k in (1,2)];rec=dict(query_id=q,source_query_id=row['query_id'],variant=variant,status='generated' if min(pure)>0 else 'no_pure_donor_region',finger_a=row['finger_a'],finger_b=row['finger_b'],image=str(p.relative_to(OUT)),image_sha256=sha(p),annotation=str(ann.relative_to(OUT)),annotation_sha256=sha(ann),cut_degrees=phi,normal_angle_degrees=float((90-phi)%180),offset_from_generation_center=offset,generation_center=[cx,cy],pure_pixels=pure,pure_area_shares=[v/int(common.sum()) for v in pure],effective_donor_a_share=float(alpha[common].mean()),alignment=info['transform'])
   records.append(rec)
  print(f'Generazione {index+1}/20: {row["query_id"]}',flush=True)
 write(OUT/'manifest.json',records)
 # First five planned pairs, not selected for appearance or recognition.
 sheet=Image.new('RGB',(4*260,5*310),'white');draw=ImageDraw.Draw(sheet)
 for i,row in enumerate(selected[:5]):
  for j,var in enumerate(VARIANTS):
   r=next(r for r in records if r['source_query_id']==row['query_id'] and r['variant']==var);x,y=260*j,310*i;draw.text((x+8,y+5),var,fill='black');draw.text((x+8,y+23),row['query_id'],fill='black')
   if r.get('image'):
    im=ImageOps.contain(Image.open(OUT/r['image']).convert('RGB'),(245,245));sheet.paste(im,(x+(260-im.width)//2,y+48));draw.text((x+8,y+294),f'angolo {r["normal_angle_degrees"]:.1f}; offset {r["offset_from_generation_center"]:+.0f}',fill='black')
   else:draw.text((x+8,y+80),r['status'],fill='red')
 sheet.save(OUT/'generation_comparison.png')
 write(OUT/'preflight.json',dict(zero_training_updates=True,attempts=80,baseline_reconstruction_exact=True,validation_only=True,generated=sum(r['status']=='generated' for r in records)))
 return records,protocol

def native(row):
 dest=OUT/'native'/(row['query_id']+'.npz')
 if dest.exists():
  with np.load(dest) as z:return {k:z[k] for k in z.files}
 if row['variant']=='originale':
  old=closed.OUT/'geometry/validation/native'/(row['source_query_id']+'.npz')
  with np.load(old) as z:result={k:z[k] for k in ('mcc','angles','offsets','center','shape')}
 else:
  source=OUT/row['image'];assert sha(source)==row['image_sha256'];pixels=np.asarray(Image.open(source).convert('L'))
  with TemporaryDirectory(dir=OUT) as name:
   folder=Path(name);closed.transfer.command([closed.transfer.BIN/'mindtct','-m1',source,folder/'raw']);points=retain(read_xyt(folder/'raw.xyt'),pixels.shape[1],pixels.shape[0],frame=True)
   cuts,fg=hypotheses(pixels,points);cuts=[c for c in cuts if c['eligible']];subsets=[points]+[points[ix] for c in cuts for ix in c['indices']];scores=[];lookup={};mcc=closed.transfer.mcc
   for subset in subsets:
    key=subset.tobytes()
    if key not in lookup:
     p=folder/'query.xyt';p.write_text(''.join(' '.join(map(str,x))+'\n' for x in subset));c=mcc.cylinders(p);s=np.array([mcc.matcher.match_cylinder_sets(c,ref,mcc.parameters).score for ref in mcc.refs]);lookup[key]=np.array([s[col].max() for col in mcc.columns])
    scores.append(lookup[key])
   result=dict(mcc=np.asarray(scores),angles=np.asarray([c['angle'] for c in cuts]),offsets=np.asarray([c['offset'] for c in cuts]),center=np.asarray(fg['center'] or [0,0]),shape=np.asarray(pixels.shape))
 tmp=dest.with_suffix('.tmp')
 with tmp.open('wb') as stream:np.savez_compressed(stream,**result)
 tmp.replace(dest)
 return result

@torch.inference_mode()
def run(records,protocol):
 successful=[r for r in records if r['status']=='generated'];start=time.monotonic()
 with ProcessPoolExecutor(max_workers=2,initializer=setup) as pool:
  for k,_ in enumerate(pool.map(native,successful),1):print(f'MCC {k}/{len(successful)} | elapsed {(time.monotonic()-start)/60:.1f} min',flush=True)
 device='mps' if torch.backends.mps.is_available() else 'cpu';torch.set_num_threads(4);model=train.dual.Dual().eval().to(device);state=torch.load(closed.NIGHT/'DualeOverlap/best.pt',map_location='cpu',weights_only=False);assert state['step']==12000;model.load_state_dict(state['model']);del state
 gallery=read(closed.BASE['validation']/'protocol.json');ids=gallery['fingers'];cols=[[k for k,g in enumerate(gallery['gallery_records']) if int(g['finger'])==f] for f in ids];refs=[]
 tensors=torch.stack([closed.transfer.intact_tensor(g) for g in gallery['gallery_records']])
 for batch in tensors.split(16):refs.append(model(batch.to(device),reference=True).cpu())
 refs=torch.cat(refs);left,right=np.triu_indices(20,1);results=[]
 for row in successful:
  dest=OUT/'scores'/(row['query_id']+'.npz');a=train.resize(np.asarray(Image.open(OUT/row['image']).convert('L')));e,_=model(train.base.as_tensor(a)[None].to(device));s=e.cpu()@refs.T;ds=torch.stack([s[:,:,c].max(-1).values for c in cols],-1).numpy()
  if row['variant']=='originale':
   completed=read(closed.NIGHT/'completed.json');path=ROOT/completed['DualeOverlap']['best_validation_folder']/'validation_scores'/(row['source_query_id']+'.npz')
   with np.load(path) as z:np.testing.assert_allclose(ds,z['scores'].reshape(1,2,20),atol=2e-5,rtol=2e-5)
  with np.load(OUT/'native'/(row['query_id']+'.npz')) as z:m=z['mcc'];center=z['center'];nangles=z['angles'];noff=z['offsets']
  g=m[0];globalpair=np.where(np.minimum(g[left],g[right])>0,g[left]+g[right],0)[None];regional=closed.transfer.pair_scores(m[1:],left,right,True)[None];neural=closed.transfer.pair_scores(ds,left,right)[None];mix,valid,tol=closed.apply(closed.ingredients(regional,neural),protocol['fusion_config']);target=sorted([ids.index(int(row[k])) for k in ('finger_a','finger_b')]);ti=int(np.flatnonzero((left==target[0])&(right==target[1]))[0])
  met={n:closed.metrics(x,va,np.array([ti]),t) for n,x,va,t in [('MCC globale',globalpair,globalpair>0,1e-7),('MCC regionale',regional,regional>0,1e-7),('MCC regionale + DualeOverlap',mix,valid,tol)]}
  normal=np.array([np.cos(np.deg2rad(row['normal_angle_degrees'])),np.sin(np.deg2rad(row['normal_angle_degrees']))]);originalnormal=np.array([np.sin(np.deg2rad(row['cut_degrees'])),np.cos(np.deg2rad(row['cut_degrees']))]);sign=1 if normal@originalnormal>0 else -1;offset_actual=sign*(row['offset_from_generation_center']+originalnormal@(np.asarray(row['generation_center'])-center))
  results.append(dict(query_id=row['query_id'],source_query_id=row['source_query_id'],variant=row['variant'],metrics=met,eligible_cuts=len(nangles),nearest_grid_angle_distance=float(min(abs((row['normal_angle_degrees']-a+90)%180-90) for a in GRID['angles'])),true_line_offset_from_recognizer_center=float(offset_actual),effective_donor_a_share=row['effective_donor_a_share']))
  np.savez_compressed(dest,dual=ds,mcc_global=globalpair,mcc_regional=regional,fusion=mix)
 write(OUT/'per_case_results.json',results)
 lookup={(r['source_query_id'],r['variant']):r for r in results};complete=[r['query_id'] for r in protocol['sources'] if all((r['query_id'],v) in lookup for v in VARIANTS)]
 summary={};lines=['# Pilota geometry decentrata e off-grid — validation','','20 pairs fixed before outcomes, four variants each. Same alignment, common mask and60px blending; angles/offsets changed without reoptimizing cut quality. Parameters, weights, gallery and recognizer grid frozen. Stress test, not reproduction of the optimized Ferrara generator.','',f'Pairs with all four variants generated: {len(complete)}/20. Table uses only this shared paired subset; JSON also reports all generated cases and failures.','', '| Variante | Generati/tentativi | MCC global rank1 ↑ | MCC regional rank1 ↑ | MCC regional + DualeOverlap rank1 ↑ |','|---|---:|---:|---:|---:|']
 for variant in VARIANTS:
  allgen=[r for r in results if r['variant']==variant];paired=[lookup[(q,variant)] for q in complete];summary[variant]=dict(attempts=20,generated=len(allgen),paired_total=len(paired),methods={})
  cells=[]
  for name in protocol['methods']:
   counts={str(k):sum(r['metrics'][name]['ranks'][str(k)] for r in paired) for k in (1,3,5,10)};summary[variant]['methods'][name]=dict(paired_ranks=counts,all_generated_ranks={str(k):sum(r['metrics'][name]['ranks'][str(k)] for r in allgen) for k in (1,3,5,10)})
   cells.append(f'{counts["1"]}/{len(paired)} ({100*counts["1"]/len(paired):.1f}%)' if paired else 'unavailable')
  lines.append('| '+variant+f' | {len(allgen)}/20 | '+' | '.join(cells)+' |')
 write(OUT/'results.json',summary)
 lines+=['','![First five fixed pairs](confronto_generazione.png)','','20 pairs are a pilot: one error changes5 percentage points, and pairs share fingers. A drop can reflect reduced donor information or seam quality, not only the grid. Manifest records pure areas and actual donor shares. Baseline is not necessarily on the15° grid: original generator uses3° steps. Angular variant places the normal halfway between15° grid angles; decentering is40px from generator common center, not necessarily40px from recognizer center. Actual relative values recorded per case. No recognition-guided threshold/angle/offset choice. No training or test.']
 (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
 assert all(sha(ROOT/p)==h for p,h in protocol['hashes'].items())
 write(OUT/'final_integrity.json',dict(frozen_inputs_unchanged=True,baseline_pixels_exact=True,baseline_neural_scores_replayed=True,no_training=True,no_test=True,seconds=time.monotonic()-start))
 print('\n'.join(lines[:12]),flush=True)

def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');a=parser.parse_args();cv2.setNumThreads(1)
 records,protocol=prepare()
 if a.run:run(records,protocol)
 else:print(f'Preparazione terminata: {sum(r["status"]=="generated" for r in records)}/80 images. No matching or training started.',flush=True)
if __name__=='__main__':main()
