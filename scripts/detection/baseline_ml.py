"""Single-image morph detection baseline: donor-disjoint train CV, validation only."""
import argparse, csv, json, hashlib, sys, time, random, pickle, warnings
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import cv2
from PIL import Image
import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.exceptions import ConvergenceWarning
from ridge_features import extract, CONFIG as FEATURE_CONFIG, NAMES, NUISANCE
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'outputs/generation/ferrara_train_validation_v2'
OUT=ROOT/'outputs/detector_ml_v1'
CS=[.01,.1,1.,10.]
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(p)
def freeze(p,x):
 x=json.loads(json.dumps(x))
 if p.exists():assert read(p)==x,f'Protocol differs: {p}'
 else:write(p,x)
@lru_cache(maxsize=32)
def image(path):
 with Image.open(ROOT/path) as im:return np.asarray(im.convert('L'),np.float32)
def prepare():
 OUT.mkdir(exist_ok=True);originals=list(csv.DictReader((ROOT/'data/protocol_a_v1/images.csv').open()));natural=[r for r in originals if r['split'] in ('train','validation') and r['active']=='1' and 1<=int(r['scan'])<=4];assert len(natural)==320
 manifests={s:[r for r in read(SOURCE/s/'manifest.json') if r['status']=='generated'] for s in ('train','validation')};assert len(manifests['train'])==13550 and len(manifests['validation'])==1441
 fingers={s:sorted({int(r['finger']) for r in natural if r['split']==s}) for s in manifests};assert len(fingers['train'])==60 and len(fingers['validation'])==20 and not set(fingers['train'])&set(fingers['validation'])
 shuffled=fingers['train'].copy();random.Random(42).shuffle(shuffled);folds=[sorted(shuffled[i:i+20]) for i in range(0,60,20)]
 jobs=[dict(kind='natural',row=r) for r in natural]+[dict(kind='triplet',split=s,row=r) for s,rows in manifests.items() for r in rows]
 deps=[Path(__file__),Path(extract.__code__.co_filename),ROOT/'data/protocol_a_v1/images.csv',SOURCE/'train/manifest.json',SOURCE/'validation/manifest.json']
 hashes={str(p.relative_to(ROOT)):sha(p) for p in deps};sourcehash={r['path']:r['sha256'] for r in natural}
 meta={r['path']:r for r in natural}
 for split,rows in manifests.items():
  for row in rows:
   assert row['split']==split and 1<=int(row['scan'])<=4
   for pathkey,fingerkey in [('source_a','finger_a'),('source_b','finger_b')]:
    parent=meta[row[pathkey]];assert parent['split']==split and parent['finger']==str(row[fingerkey]) and parent['scan']==str(row['scan'])
 for path,h in sourcehash.items():assert sha(ROOT/path)==h
 protocol=dict(seed=42,scope='Train/validation only. No test, no gallery, no donor masks at inference. Explicit ML fitting only with --run.',features=FEATURE_CONFIG,feature_names=NAMES,nuisance_names=NUISANCE,model='Weighted StandardScaler + L2 LogisticRegression lbfgs max_iter2000',C_grid=CS,folds=folds,cross_validation='3 folds of20 TRAIN fingers. Fit only within remaining40, evaluate only within held20; cross-fold chimeras and their processed controls excluded. Standardization fitted per training fold, no leakage from held data.',selection='Separately for ridge and nuisance-only models: largest mean across3 folds of minimum ROC-AUC(natural vs chimera, processed vs chimera); first/smaller C at exact ties.',weighting='Total fit weight shares: chimera0.5, natural0.25, processed0.25. Normalize total to number of fitting rows. No sklearn class_weight on top.',negative_controls='Two per chimera: original donor A under common footprint, warped donor B under same footprint. One identity in each image. Known transform/mask used for construction only, not feature input; both parents retained for split dependencies.',controls_limit='These control crop/warp/footprint but not all blend artifacts. No proof of biological realism, presentation-attack detection or ability to identify two distinct donors from features.',threshold='Validation only: max of upper-tail thresholds separately on natural and processed controls, nominal false-alarm caps1/5/10%; main5%. Report both false alarm rates and chimera miss rate separately.',metrics='ROC-AUC and empirical EER by negative subtype, and equal-mixture negative combined curve. Detection EER distinct from verification EER. No Wilson iid claims.',failure_policy='Feature failures retained as indeterminate, counted per class; no replacement. Report available-case metrics and coverage; cannot claim error-free full pipeline when failures exist.',hashes=hashes,source_hashes=sourcehash,versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,opencv=cv2.__version__))
 freeze(OUT/'protocol.json',protocol);(OUT/'cache').mkdir(exist_ok=True)
 return jobs,protocol

def case(task):
 cv2.setNumThreads(1)
 if task['kind']=='natural':
  r=task['row'];key='natural_'+r['split']+'_'+r['finger']+'_'+r['scan'];meta=dict(split=r['split'],parents=[int(r['finger'])],kind='natural',label=0,sample_id=key);dest=OUT/'cache'/(key+'.json')
  if dest.exists():return read(dest)
  assert sha(ROOT/r['path'])==r['sha256'];value=dict(rows=[dict(meta,**extract(image(r['path'])))])
 else:
  r=task['row'];split=task['split'];dest=OUT/'cache'/(r['query_id']+'.json')
  ip=SOURCE/split/r['image'];ap=SOURCE/split/r['annotation'];assert sha(ip)==r['image_sha256'] and sha(ap)==r['annotation_sha256']
  if dest.exists():return read(dest)
  with Image.open(ip) as im:pixels=np.asarray(im.convert('L'))
  with np.load(ap) as z:common=z['region']>0
  a=image(r['source_a']);b=image(r['source_b']);aligned=cv2.warpAffine(b,np.asarray(r['generator_info']['transform']),a.shape[::-1],borderValue=255)
  control_a=np.where(common,a,255).astype('uint8');control_b=np.where(common,aligned,255).round().astype('uint8');assert pixels.shape==control_a.shape==control_b.shape
  meta=dict(split=split,parents=sorted([int(r['finger_a']),int(r['finger_b'])]),source_query_id=r['query_id'])
  value=dict(rows=[dict(meta,sample_id=r['query_id']+'_'+kind,kind=kind,label=label,**extract(im)) for kind,label,im in [('chimera',1,pixels),('processed',0,control_a),('processed',0,control_b)]])
  value['rows'][2]['sample_id']=r['query_id']+'_processed_b';value['rows'][1]['sample_id']=r['query_id']+'_processed_a'
 write(dest,value);return value

def arrays(rows):
 valid=[r for r in rows if r['valid']];x=np.asarray([r['features'] for r in valid]);nu=np.asarray([r['nuisance'] for r in valid]);y=np.asarray([r['label'] for r in valid]);kind=np.asarray([r['kind'] for r in valid]);return valid,x,nu,y,kind

def weights(kind):
 w=np.zeros(len(kind))
 for k,share in [('chimera',.5),('natural',.25),('processed',.25)]:
  ix=kind==k;assert ix.any(),k;w[ix]=len(kind)*share/ix.sum()
 assert np.isclose(w.sum(),len(kind));return w

def fit(x,y,kind,C):
 w=weights(kind);sc=StandardScaler().fit(x,sample_weight=w);model=LogisticRegression(C=C,solver='lbfgs',max_iter=2000,random_state=42)
 with warnings.catch_warnings():warnings.simplefilter('error',ConvergenceWarning);model.fit(sc.transform(x),y,sample_weight=w)
 return sc,model

def score(model,x):sc,clf=model;return clf.decision_function(sc.transform(x))
def curves(y,s,kind):
 result={}
 for negative in ['natural','processed','combined']:
  ix=(kind=='chimera')|((kind==negative) if negative!='combined' else (y==0));yy=y[ix];ss=s[ix];kk=kind[ix]
  ww=weights(kk) if negative=='combined' else np.where(yy==1,.5/max((yy==1).sum(),1),.5/max((yy==0).sum(),1))
  fpr,tpr,th=roc_curve(yy,ss,sample_weight=ww,drop_intermediate=False);fnr=1-tpr;j=int(np.argmin(abs(fpr-fnr)));result[negative]=dict(auc=float(roc_auc_score(yy,ss,sample_weight=ww)),eer=float((fpr[j]+fnr[j])/2),eer_fpr=float(fpr[j]),eer_fnr=float(fnr[j]),threshold=float(th[j]) if np.isfinite(th[j]) else None)
 return result

def thresholds(s,kind):
 result={}
 for cap in [.01,.05,.1]:
  ts=[]
  for negative in ['natural','processed']:
   neg=np.sort(s[kind==negative]);budget=int(cap*len(neg));ts.append(float(np.nextafter(neg[-budget-1],np.inf)))
  result[str(cap)]=max(ts)
 return result

def operating(y,s,kind,th):
 result={}
 for k in ['natural','processed','chimera']:
  ix=kind==k;wrong=(s[ix]<th) if k=='chimera' else (s[ix]>=th);result[k]=dict(total=int(ix.sum()),errors=int(wrong.sum()),error_rate=float(wrong.mean()))
 return result

def checks(jobs):
 # Deterministic image-only extraction, stripe orientation and foreground dependencies.
 yy,xx=np.indices((160,160));stripe=(127+100*np.sin(2*np.pi*xx/8)).astype('uint8');a=extract(stripe);b=extract(stripe.copy());assert a['valid'] and a==b and len(a['features'])==80
 constant=extract(np.full((160,160),255,'uint8'));assert not constant['valid']
 tasks=[next(t for t in jobs if t['kind']=='triplet' and t['split']==s) for s in ('train','validation')]+[next(t for t in jobs if t['kind']=='natural' and t['row']['split']==s) for s in ('train','validation')]
 results=[case(t) for t in tasks];assert all(r['valid'] for x in results for r in x['rows'])
 example=next(t for t in tasks if t['kind']=='triplet');r=example['row'];split=example['split'];pixels=np.asarray(Image.open(SOURCE/split/r['image']).convert('L'))
 with np.load(SOURCE/split/r['annotation']) as z:common=z['region']>0
 control=np.where(common,image(r['source_a']),255).astype('uint8');sheet=Image.new('RGB',(640,350),'white');from PIL import ImageDraw, ImageOps
 draw=ImageDraw.Draw(sheet)
 for j,(label,im) in enumerate([('Chimera',pixels),('Monodonor control, same footprint',control)]):
  thumb=ImageOps.contain(Image.fromarray(im).convert('RGB'),(300,300));sheet.paste(thumb,(j*320+(320-thumb.width)//2,30));draw.text((j*320+8,8),label,fill='black')
 sheet.save(OUT/'control_example.png');write(OUT/'preflight.json',dict(deterministic_features=True,constant_image_flagged=True,feature_count=80,real_cases_checked=8,no_model_fitting=True,no_test=True))

def run(jobs,protocol):
 start=time.monotonic();pending=[]
 for task in jobs:
  if task['kind']=='natural':r=task['row'];key='natural_'+r['split']+'_'+r['finger']+'_'+r['scan']
  else:key=task['row']['query_id']
  if not (OUT/'cache'/(key+'.json')).exists():pending.append(task)
 print(f'Estrazione caratteristiche: {len(pending)}/{len(jobs)} new cases (each chimera also produces two controls).',flush=True)
 if pending:
  pool=ProcessPoolExecutor(max_workers=2)
  try:
   futures=[pool.submit(case,j) for j in pending]
   for n,f in enumerate(as_completed(futures),1):
    f.result()
    if n%100==0 or n==len(pending):
     elapsed=time.monotonic()-start;print(f'Caratteristiche {n}/{len(pending)} | {elapsed/60:.1f}min elapsed | estimated remaining {elapsed/n*(len(pending)-n)/60:.1f}min',flush=True)
  except BaseException:pool.shutdown(wait=False,cancel_futures=True);raise
  else:pool.shutdown(wait=True)
 allrows=[]
 for task in jobs:allrows.extend(case(task)['rows'])
 failures={s:{k:sum(not r['valid'] for r in allrows if r['split']==s and r['kind']==k) for k in ['natural','processed','chimera']} for s in ['train','validation']};write(OUT/'coverage.json',dict(failures=failures,totals={s:{k:sum(r['split']==s and r['kind']==k for r in allrows) for k in ['natural','processed','chimera']} for s in ['train','validation']}))
 tr,x,nu,y,kind=arrays([r for r in allrows if r['split']=='train']);val,vx,vnu,vy,vkind=arrays([r for r in allrows if r['split']=='validation']);assert not set(f for r in tr for f in r['parents'])&set(f for r in val for f in r['parents'])
 grids={};selections={}
 for feature_name,xx in [('creste',x),('solo_geometria_controllo',nu)]:
  grid=[]
  for C in CS:
   folds=[]
   for fold,held in enumerate(protocol['folds']):
    held=set(held);fitix=np.array([not held.intersection(r['parents']) for r in tr]);evalix=np.array([set(r['parents'])<=held for r in tr]);assert not np.any(fitix&evalix)
    fitparents={f for i,r in enumerate(tr) if fitix[i] for f in r['parents']};evalparents={f for i,r in enumerate(tr) if evalix[i] for f in r['parents']};assert not fitparents&evalparents
    model=fit(xx[fitix],y[fitix],kind[fitix],C);s=score(model,xx[evalix]);cv=curves(y[evalix],s,kind[evalix]);folds.append(dict(fold=fold+1,fit_rows=int(fitix.sum()),evaluation_rows=int(evalix.sum()),crossing_excluded=int((~fitix&~evalix).sum()),curves=cv,worst_auc=min(cv['natural']['auc'],cv['processed']['auc'])))
   entry=dict(C=C,folds=folds,mean_worst_auc=float(np.mean([f['worst_auc'] for f in folds])));grid.append(entry);write(OUT/('cross_validation_'+feature_name+'.json'),grid);print(f'CV {feature_name} C={C}: AUC peggiore media {entry["mean_worst_auc"]:.4f}',flush=True)
  grids[feature_name]=grid;selections[feature_name]=max(grid,key=lambda e:e['mean_worst_auc'])
 selected=selections['creste'];write(OUT/'training_cv_choice.json',dict(selected_C={n:s['C'] for n,s in selections.items()},grids=grids,selection_uses_validation=False));models={};results={}
 for name,trainx,valx in [('creste',x,vx),('solo_geometria_controllo',nu,vnu)]:
  model=fit(trainx,y,kind,selections[name]['C']);vs=score(model,valx);ts=thresholds(vs,vkind);models[name]=model;curve=curves(vy,vs,vkind);profiles={k:dict(threshold=t,errors=operating(vy,vs,vkind,t)) for k,t in ts.items()};results[name]=dict(selected_C=selections[name]['C'],curves=curve,profiles=profiles)
  for k,p in profiles.items():
   for neg in ['natural','processed']:assert p['errors'][neg]['errors']<=int(float(k)*p['errors'][neg]['total'])
  np.savez_compressed(OUT/(name+'_validation.npz'),score=vs,label=vy,kind=vkind,sample_id=np.asarray([r['sample_id'] for r in val]))
 with (OUT/'models.pkl').open('wb') as f:pickle.dump(dict(models=models,feature_names=NAMES,nuisance_names=NUISANCE,selected_C={n:s['C'] for n,s in selections.items()},protocol_sha256=sha(OUT/'protocol.json')),f)
 write(OUT/'validation_results.json',results)
 import os
 os.environ.setdefault('MPLCONFIGDIR',str(OUT/'plot_cache'))
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from scipy.special import ndtri
 fig,axes=plt.subplots(1,2,figsize=(10,4))
 for negative in ['natural','processed']:
  vs=score(models['creste'],vx);ix=(vkind=='chimera')|(vkind==negative);fpr,tpr,_=roc_curve(vy[ix],vs[ix],drop_intermediate=False)
  axes[0].plot(fpr,tpr,label=negative);axes[1].plot(ndtri(np.clip(fpr,1e-4,1-1e-4)),ndtri(np.clip(1-tpr,1e-4,1-1e-4)),label=negative)
 axes[0].plot([0,1],[0,1],ls='--',color='gray');axes[0].set_xlabel('False alarms');axes[0].set_ylabel('Chimeras detected');axes[0].set_title('ROC validation')
 ticks=np.array([.001,.01,.05,.2,.5,.8,.95,.99]);axes[1].set_xticks(ndtri(ticks),[str(100*v) for v in ticks]);axes[1].set_yticks(ndtri(ticks),[str(100*v) for v in ticks]);axes[1].set_xlabel('False alarms (%)');axes[1].set_ylabel('Missed chimeras (%)');axes[1].set_title('DET validation')
 for ax in axes:ax.grid(alpha=.25);ax.legend()
 fig.tight_layout();fig.savefig(OUT/'roc_det_validation.png',dpi=160);plt.close(fig)

 # Feature influence in standardized units: association only, not causal explanation.
 coef=models['creste'][1].coef_[0];write(OUT/'coefficienti.json',[dict(feature=NAMES[i],coefficient=float(coef[i])) for i in np.argsort(-abs(coef))])
 for p,h in {**protocol['hashes'],**protocol['source_hashes']}.items():assert sha(ROOT/p)==h
 write(OUT/'completed.json',dict(no_test=True,source_hashes_unchanged=True,cv_folds=3,selected_C=selected['C'],seconds=time.monotonic()-start))
 lines=['# Baseline ML di rilevamento — train CV e validation','','Single image, no reference or identity input. Class1 is a two-donor chimera; class0 is an authentic original or transformed monodonor control. Test remains excluded.','',f'Ridge-model C selected exclusively by CV on60 training fingers: {selected["C"]}; controllo geometria: {selections["solo_geometria_controllo"]["C"]}. Three finger-disjoint folds; cross-group chimeras excluded per fold; normalization fitted only on that fold training rows.','', '| Method | Authentic AUC ↑ | Control AUC ↑ | Authentic EER ↓ | Control EER ↓ | Missed chimeras ↓ at5% validation profile | Authentic false alarms ↓ | Control false alarms ↓ |','|---|---:|---:|---:|---:|---:|---:|---:|']
 for name,r in results.items():
  c=r['curves'];p=r['profiles']['0.05']['errors'];lines.append(f'| {name} | {c["natural"]["auc"]:.4f} | {c["processed"]["auc"]:.4f} | {100*c["natural"]["eer"]:.2f}% | {100*c["processed"]["eer"]:.2f}% | {100*p["chimera"]["error_rate"]:.2f}% | {100*p["natural"]["error_rate"]:.2f}% | {100*p["processed"]["error_rate"]:.2f}% |')
 lines+=['','## Interpretazione e limiti','','Thresholds are calibrated on this validation set, not independently guaranteed. Training CV selects C and does not replace test. Empirical EER averages false alarms/misses at the closest observed ROC point, not a single binomial rate. No iid interval: images share fingers. Indeterminate/failed features remain in copertura.json; metrics here condition on successful extraction.','', 'Geometry-only is a shortcut control, not a candidate to promote. If it separates classes, attributing performance to ridges requires caution. Monodonor controls match footprint/transform but not every blending artifact. Detection does not establish dual-identity recognition, physical realism or sensor resistance. No PAD/ISO compliance claim: explicit false-alarm/miss rates are reported.','', 'Features:80 summaries of coherence, axial orientation variation/residuals, coherence discontinuities, ridge-band energy/concentration and frequency variation. Main model excludes area, coordinates, true masks, names and minutia counts. Identical pixel extraction for all classes; eroded foreground and automatically selected interior blocks. Geometry is a separate control.','', 'References: orientation/frequency are classical ridge information, not reproduction of a published detector: [Hong, Wan and Jain1998](https://biometrics.cse.msu.edu/Publications/Fingerprint/MSU-CPS-97-35fenhance.pdf). Classifier and curves: [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html), [roc_curve](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_curve.html). Features, controls and protocol form a project adaptation; no absolute novelty claim.','', '![Esempio controllo](control_example.png)','', '![ROC e DET validation](roc_det_validation.png)']
 (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines[:10]),flush=True)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');a=p.parse_args();jobs,protocol=prepare()
 allowed={str((ROOT/r).resolve()) for r in protocol['source_hashes']}
 def guard(event,args):
  if event=='open' and args and isinstance(args[0],(str,bytes)):
   path=str(args[0]);resolved=str(Path(path).resolve())
   if '/data/originals/' in resolved and resolved not in allowed:raise PermissionError('Unauthorized original image: only train/validation source scans1–4 are allowed.')
   if any(v in resolved for v in ['ferrara_test_fvc2002','outputs/final_test_v1','outputs/test_chimere_esterne']):raise PermissionError('Test excluded from baseline')
 sys.addaudithook(guard);checks(jobs);print('Checks passed: reproducible features, uniform-image indeterminate handling, valid real cases. No fitting during checks.',flush=True)
 if a.run:run(jobs,protocol)
 else:print('Plan ready. --run starts extraction, CV and baseline fitting; no test.',flush=True)
if __name__=='__main__':main()
