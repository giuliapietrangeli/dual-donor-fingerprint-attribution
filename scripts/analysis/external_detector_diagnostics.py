"""Exploratory read-only detector error diagnosis; no model inference or fitting."""
import json, csv, sys, time, multiprocessing as mp
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2
import torch
from PIL import Image, ImageDraw, ImageOps, ImageFont
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts'/p) for p in ('detection','generation')]
import external_test as e
import baseline_ml as b
OUT=ROOT/'outputs/external_detector_diagnostics_v1'
FEATURES=['foreground_fraction','foreground_width','foreground_height','local_contrast','laplacian_variance','coherence','orientation_jump','border_contact','area_vs_original']
def read(p):return b.read(p)
def sha(p):return b.sha(p)
def write(p,x):b.write(p,x)
def setup():torch.set_num_threads(1);cv2.setNumThreads(1)
def quality(raw):
 a=e.c.resize_pad(raw).astype('float32')/255;mu=cv2.boxFilter(a,-1,(17,17));variance=np.maximum(cv2.boxFilter(a*a,-1,(17,17))-mu*mu,0);mask=((variance>80/255**2)&(mu<245/255)).astype('uint8');mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((13,13),'uint8'));n,l,stats,_=cv2.connectedComponentsWithStats(mask,8)
 if n>1:mask=(l==1+np.argmax(stats[1:,cv2.CC_STAT_AREA])).astype('uint8')
 fg=cv2.erode(mask,np.ones((5,5),'uint8'))>0;ys,xs=np.nonzero(mask)
 if not fg.any():return dict(foreground_fraction=float(mask.mean()),foreground_width=0.,foreground_height=0.,local_contrast=0.,laplacian_variance=0.,coherence=0.,orientation_jump=0.,border_contact=0.)
 gx=cv2.Sobel(a,cv2.CV_32F,1,0);gy=cv2.Sobel(a,cv2.CV_32F,0,1);u=cv2.boxFilter(gx*gx-gy*gy,-1,(17,17));v=cv2.boxFilter(2*gx*gy,-1,(17,17));p=cv2.boxFilter(gx*gx+gy*gy,-1,(17,17));length=np.hypot(u,v);coh=length/np.maximum(p,1e-10);ux=u/np.maximum(length,1e-10);uy=v/np.maximum(length,1e-10);jumps=[]
 for dy,dx in [(16,0),(0,16)]:
  y1=slice(0,320-dy);y2=slice(dy,320);x1=slice(0,320-dx);x2=slice(dx,320);valid=fg[y1,x1]&fg[y2,x2]&(coh[y1,x1]>.4)&(coh[y2,x2]>.4);dot=ux[y1,x1]*ux[y2,x2]+uy[y1,x1]*uy[y2,x2];jumps.extend((np.arccos(np.clip(dot[valid],-1,1))/np.pi)[::16].tolist())
 lap=cv2.Laplacian(a,cv2.CV_32F,ksize=3);frame=np.zeros((320,320),bool);frame[:8]=True;frame[-8:]=True;frame[:,:8]=True;frame[:,-8:]=True
 return dict(foreground_fraction=float(mask.mean()),foreground_width=float((xs.max()-xs.min()+1)/320),foreground_height=float((ys.max()-ys.min()+1)/320),local_contrast=float(np.sqrt(variance[fg]).mean()),laplacian_variance=float(lap[fg].var()),coherence=float(np.clip(coh[fg],0,1).mean()),orientation_jump=float(np.mean(jumps)) if jumps else 0.,border_contact=float((mask.astype(bool)&frame).sum()/max(mask.sum(),1)))

def measure(task):
 name,gi,row,scores,natural=task;items=e.pixels(dict(kind='triplet',database=name,group=gi,row=row));result=[];mat=np.asarray(row['generator_info']['transform']);h,w=np.asarray(b.image(row['source_a'])).shape;center=np.array([(w-1)/2,(h-1)/2]);shift=mat[:,:2]@center+mat[:,2]-center
 for sid,kind,label,pixels in items:
  q=quality(pixels);role='control_a' if sid.endswith('_control_a') else 'control_b' if sid.endswith('_control_b') else 'chimera';score=scores[sid];value=dict(database=name,group=gi,sample_id=sid,query_id=row['query_id'],kind=kind,role=role,score=float(score),label=label,**q,warp_abs_degrees=float(abs(np.degrees(np.arctan2(mat[1,0],mat[0,0])))),warp_center_shift=float(np.linalg.norm(shift)),generator_overlap=float(row['generator_info']['sampled_overlap']))
  if kind=='processed':
   suffix='a' if role=='control_a' else 'b';finger=int(row['finger_'+suffix]);original=natural[finger,int(row['scan'])];value.update(source_finger=finger,source_scan=int(row['scan']),original_score=original['score'],score_change=score-original['score'],area_vs_original=q['foreground_fraction']/max(original['foreground_fraction'],1e-12))
  else:value.update(source_finger=-1,source_scan=int(row['scan']),original_score=None,score_change=None,area_vs_original=None)
  result.append(value)
 return result

def describe(rows,features):
 return {f:dict(median=float(np.median([r[f] for r in rows if r[f] is not None])),q25=float(np.quantile([r[f] for r in rows if r[f] is not None],.25)),q75=float(np.quantile([r[f] for r in rows if r[f] is not None],.75))) for f in features if any(r[f] is not None for r in rows)}

def sheet(name,rows,lookup,natural,threshold):
 rng=np.random.default_rng(20261121);selected=[]
 for role in ['control_a','control_b']:
  for error in [True,False]:
   candidates=sorted([r for r in rows if r['role']==role and bool(r['score']>=threshold)==error],key=lambda r:r['sample_id']);indices=rng.choice(len(candidates),min(2,len(candidates)),replace=False);selected.extend(candidates[i] for i in indices)
 fontpath=Path('/System/Library/Fonts/Supplemental/Arial.ttf');font=ImageFont.truetype(str(fontpath),12) if fontpath.exists() else ImageFont.load_default();canvas=Image.new('RGB',(840,310*len(selected)),'white');draw=ImageDraw.Draw(canvas)
 for k,r in enumerate(selected):
  meta=lookup[r['query_id']];suffix='a' if r['role']=='control_a' else 'b';raw=b.image(meta['source_'+suffix]).astype('uint8');processed=next(im for sid,kind,label,im in e.pixels(dict(kind='triplet',database=name,group=r['group'],row=meta)) if sid==r['sample_id']);tensor,_=e.c.preprocess(e.c.resize_pad(processed));net=np.clip((tensor.numpy()[0]+1)*127.5,0,255).astype('uint8')
  for j,(title,image) in enumerate([('Original donor image',raw),('Monodonor control',processed),('Input normalizzato CNN',net)]):
   im=ImageOps.contain(Image.fromarray(image).convert('RGB'),(260,240));canvas.paste(im,(j*280+(280-im.width)//2,k*310+28));draw.text((j*280+8,k*310+5),title,font=font,fill='black')
  draw.text((8,k*310+272),f'{r["sample_id"]} | '+('FALSE ALARM' if r['score']>=threshold else 'CORRETTO'),font=font,fill='red' if r['score']>=threshold else 'black');draw.text((8,k*310+290),f'Score originale {r["original_score"]:.2f} -> controllo {r["score"]:.2f}; threshold {threshold:.2f}; area relativa {r["area_vs_original"]:.2f}',font=font,fill='black')
 canvas.save(OUT/(name+'_controls.png'))
 selected_positive=[]
 for error in [True,False]:
  candidates=sorted([r for r in rows if r['role']=='chimera' and bool(r['score']<threshold)==error],key=lambda r:r['sample_id']);indices=rng.choice(len(candidates),min(3,len(candidates)),replace=False);selected_positive.extend(candidates[i] for i in indices)
 canvas=Image.new('RGB',(1080,310*len(selected_positive)),'white');draw=ImageDraw.Draw(canvas)
 for k,r in enumerate(selected_positive):
  meta=lookup[r['query_id']];pixels=np.asarray(Image.open(e.SOURCE/name/f'group_{r["group"]}'/meta['image']).convert('L'));tensor,_=e.c.preprocess(e.c.resize_pad(pixels));net=np.clip((tensor.numpy()[0]+1)*127.5,0,255).astype('uint8')
  for j,(title,image) in enumerate([('Sorgente A',b.image(meta['source_a']).astype('uint8')),('Sorgente B',b.image(meta['source_b']).astype('uint8')),('Chimera',pixels),('Input CNN',net)]):
   im=ImageOps.contain(Image.fromarray(image).convert('RGB'),(250,240));canvas.paste(im,(j*270+(270-im.width)//2,k*310+28));draw.text((j*270+8,k*310+5),title,font=font,fill='black')
  draw.text((8,k*310+272),r['sample_id']+' | '+('MISSED' if r['score']<threshold else 'RILEVATA'),font=font,fill='red' if r['score']<threshold else 'black');draw.text((8,k*310+290),f'Score {r["score"]:.2f}; threshold {threshold:.2f}',font=font,fill='black')
 canvas.save(OUT/(name+'_chimere.png'));return [r['sample_id'] for r in selected],[r['sample_id'] for r in selected_positive]

def main():
 start=time.monotonic();setup();OUT.mkdir(exist_ok=True);external=read(e.OUT/'protocol.json');threshold=external['thresholds']['0.05'];auth=read(e.AUTH/'protocol.json');deps=[Path(__file__),Path(e.__file__),Path(e.c.__file__),e.OUT/'protocol.json',e.OUT/'results.json',e.OUT/'completed.json'];hashes={str(p.relative_to(ROOT)):sha(p) for p in deps}
 write(OUT/'protocol.json',dict(scope='Retrospective exploratory diagnosis, no model/threshold changes or fitting. All external cases; native score/label association only.',threshold=threshold,features=FEATURES,quality='Image-only proxies, not certified NFIQ or isolated blur/contrast causes. Within-DB comparisons and original-to-control matched source.',sampling='seed20261121,2 each control role/error stratum and3 each chimera error stratum; no aesthetic selection',hashes=hashes))
 results={};allrows=[]
 for name,db in auth['databases'].items():
  original=[];tasks=[];lookup={};natural={}
  for gi,group in enumerate(db['groups'],1):
   path=e.OUT/name/f'group_{gi}'/'scores.npz';hashes[str(path.relative_to(ROOT))]=sha(path)
   with np.load(path) as z:scores=dict(zip(z['sample_id'].tolist(),z['score'].tolist()))
   for r in db['images']:
    if r['finger'] not in group or r['scan']>4:continue
    q=quality(b.image(r['path']).astype('uint8'));row=dict(database=name,group=gi,kind='natural',role='natural',sample_id=f'natural_{r["finger"]}_{r["scan"]}',query_id=f'natural_{r["finger"]}_{r["scan"]}',source_finger=r['finger'],source_scan=r['scan'],score=float(scores[f'natural_{r["finger"]}_{r["scan"]}']),label=0,**q,warp_abs_degrees=0.,warp_center_shift=0.,generator_overlap=None,original_score=None,score_change=None,area_vs_original=1.);original.append(row);natural[r['finger'],r['scan']]=row
   for r in read(e.SOURCE/name/f'group_{gi}'/'manifest.json'):
    if r['status']=='generated':lookup[r['query_id']]=r;tasks.append((name,gi,r,scores,natural))
  rows=[];pool=ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn'),initializer=setup)
  try:
   for n,rr in enumerate(pool.map(measure,tasks,chunksize=4),1):
    rows.extend(rr)
    if n%1000==0:print(f'Diagnosis {name} {n}/{len(tasks)} | {(time.monotonic()-start)/60:.1f}min',flush=True)
  except BaseException:pool.shutdown(wait=False,cancel_futures=True);raise
  else:pool.shutdown(wait=True)
  allrows.extend(original+rows);controls=[r for r in rows if r['kind']=='processed'];positive=[r for r in rows if r['kind']=='chimera'];summary={}
  for role in ['control_a','control_b','chimera']:
   rr=[r for r in rows if r['role']==role];errors=[r for r in rr if (r['score']<threshold if role=='chimera' else r['score']>=threshold)];correct=[r for r in rr if r not in errors];summary[role]=dict(total=len(rr),errors=len(errors),error_rate=len(errors)/len(rr),error_features=describe(errors,FEATURES),correct_features=describe(correct,FEATURES))
  false=[r for r in controls if r['score']>=threshold];from_good=[r for r in false if r['original_score']<threshold];by_source=defaultdict(list)
  for r in controls:by_source[r['source_finger'],r['source_scan']].append(r)
  source_table=[dict(finger=f,scan=s,total=len(rr),false_alarms=sum(r['score']>=threshold for r in rr),original_score=rr[0]['original_score'],median_score_change=float(np.median([r['score_change'] for r in rr]))) for (f,s),rr in by_source.items()];source_table.sort(key=lambda r:(-r['false_alarms'],r['finger'],r['scan']));quartiles={}
  for feature in FEATURES+['warp_abs_degrees','warp_center_shift']:
   values=np.asarray([r[feature] for r in controls]);bounds=np.quantile(values,[0,.25,.5,.75,1]);binids=np.searchsorted(bounds[1:4],values,side='right');quartiles[feature]=[dict(bin=k+1,lower=float(bounds[k]),upper=float(bounds[k+1]),total=int((binids==k).sum()),false_alarms=int(sum(r['score']>=threshold for r,flag in zip(controls,binids==k) if flag))) for k in range(4)]
  example_ids=sheet(name,rows,lookup,natural,threshold);results[name]=dict(summary=summary,processed_false_alarms=len(false),false_alarms_from_original_below_threshold=len(from_good),processed_score_change=dict(median=float(np.median([r['score_change'] for r in controls])),median_false_alarm=float(np.median([r['score_change'] for r in false]))),quartiles=quartiles,per_acquisition=source_table,example_ids=example_ids)
 write(OUT/'results.json',results)
 with (OUT/'measurements.csv').open('w',newline='') as f:
  cols=sorted(set().union(*(r.keys() for r in allrows)));writer=csv.DictWriter(f,fieldnames=cols);writer.writeheader();writer.writerows(allrows)
 lines=['# External detector diagnostics','','Retrospective error diagnosis with unchanged scores/threshold. No inference, training or changes. All images in both databases: originals, controls and chimeras. Sharpness/contrast measurements are proxies, not biometric certifications.','', '| Database | Control A FP, crop ↓ | Control B FP, alignment+crop ↓ | Control FP with original correctly below threshold | Median control score change |','|---|---:|---:|---:|---:|']
 for name,r in results.items():
  a,bb=r['summary']['control_a'],r['summary']['control_b'];lines.append(f'| {name} | {a["errors"]}/{a["total"]} ({100*a["error_rate"]:.2f}%) | {bb["errors"]}/{bb["total"]} ({100*bb["error_rate"]:.2f}%) | {r["false_alarms_from_original_below_threshold"]}/{r["processed_false_alarms"]} | {r["processed_score_change"]["median"]:+.3f} |')
 lines+=['','Both control classes share footprint, not pixel identity; A/B does not causally isolate one operation. Original-to-control comparison for the same finger/acquisition measures the entire preparation, not isolated crop, alignment, resampling or normalization effects.','', '## Fixed randomly sampled examples']
 for name in results:lines += ['',f'### {name}',f'![Controls and original images]({name}_controls.png)',f'![Missed and detected chimeras]({name}_chimere.png)']
 lines+=['','## Additional diagnostic data','','`measurements.csv` contains all measurements/scores; `risultati.json` reports correct/error medians/IQR, proxy quartiles and acquisitions with most errors. Quartiles use all controls in each DB, not maximum-separation selection. No p-values on correlated images or corrective thresholds. All planned measures are reported, not just favorable correlations.','', 'Random examples within error/role strata are not representative of error prevalence; prevalence uses all images, not balanced sheets. These are not causal CNN heatmaps.','', 'Diagnosis-guided changes make these databases development-observed data. Reevaluation is post-hoc comparison, not new independent external confirmation. Proposed modifications are not applied automatically.']
 (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
 for p,h in hashes.items():assert sha(ROOT/p)==h,p
 write(OUT/'integrity.json',dict(inputs_and_scores_unchanged=True,no_training=True,no_model_inference=True,images=len(allrows),seconds=time.monotonic()-start));print('\n'.join(lines[:12]),flush=True)
if __name__=='__main__':main()
