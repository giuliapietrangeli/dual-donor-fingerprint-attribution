"""Controlled nonlinear classifier comparison using existing image-only ridge features."""
import argparse, json, pickle, time
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
import baseline_ml as b
ROOT=b.ROOT;OUT=ROOT/'outputs/detector_nonlinear_ml_v1'
GRID=[dict(max_leaf_nodes=leaves,l2_regularization=l2) for leaves in (7,15) for l2 in (1.,10.)]
FIXED=dict(learning_rate=.05,max_iter=200,min_samples_leaf=50,early_stopping=False,random_state=42)
def read(p):return b.read(p)
def sha(p):return b.sha(p)
def write(p,x):b.write(p,x)
def fit(x,y,kind,config):
 model=HistGradientBoostingClassifier(**FIXED,**config)
 with threadpool_limits(limits=2):model.fit(x,y,sample_weight=b.weights(kind))
 assert model.n_iter_==200;return model

def prepare():
 OUT.mkdir(exist_ok=True);assert read(b.OUT/'completed.json')['no_test'];jobs,parent=b.prepare();rows=[];hashes={}
 for job in jobs:
  if job['kind']=='natural':r=job['row'];key='natural_'+r['split']+'_'+r['finger']+'_'+r['scan']
  else:key=job['row']['query_id']
  p=b.OUT/'cache'/(key+'.json');assert p.exists(),p;hashes[str(p.relative_to(ROOT))]=sha(p);rows.extend(read(p)['rows'])
 deps=[Path(__file__),Path(b.__file__),Path(b.extract.__code__.co_filename),b.OUT/'protocol.json',b.OUT/'completed.json',b.OUT/'validation_results.json',b.OUT/'coverage.json']
 protocol=dict(scope='Only nonlinear classifier changes. Same cached80 ridge features, six nuisance features, subjects, weights, controls, folds and selection criterion as linear baseline. No new extraction, test or CNN.',model='HistGradientBoostingClassifier, no StandardScaler (trees do not require it)',fixed=FIXED,grid=GRID,cv_folds=parent['folds'],selection='For each feature set independently: maximize mean across3 train-only donor-disjoint folds of minimum AUC(originals, processed controls); first config at ties, ordered by smaller trees then smaller L2.',early_stopping_policy='Disabled: no random image-level internal validation split; exactly200 boosting iterations for every fit.',thresholds='Reuse original validation-only cap1/5/10% policy; report performance on originals and processed controls separately. No threshold comparison on test.',hashes={str(p.relative_to(ROOT)):sha(p) for p in deps},parent_protocol_sha256=sha(b.OUT/'protocol.json'),sklearn_version=b.sklearn.__version__)
 b.freeze(OUT/'protocol.json',protocol);b.freeze(OUT/'hash_cache.json',hashes)
 tr,x,nu,y,kind=b.arrays([r for r in rows if r['split']=='train']);val,vx,vnu,vy,vkind=b.arrays([r for r in rows if r['split']=='validation']);assert len(tr)==40890 and len(val)==4403
 return protocol,hashes,tr,x,nu,y,kind,val,vx,vnu,vy,vkind

def checks():
 kind=np.asarray(['chimera']*20+['natural']*10+['processed']*30);y=(kind=='chimera').astype(int);x=np.random.default_rng(42).normal(size=(60,3));model=HistGradientBoostingClassifier(max_iter=2,max_leaf_nodes=3,min_samples_leaf=2,early_stopping=False,random_state=42)
 with threadpool_limits(limits=2):model.fit(x,y,sample_weight=b.weights(kind))
 assert np.isfinite(model.decision_function(x)).all();assert model.n_iter_==2
 write(OUT/'preflight.json',dict(weighted_nonlinear_api_synthetic_only_checked=True,no_project_image_fitting=True,no_test=True))

def run(data):
 protocol,hashes,tr,x,nu,y,kind,val,vx,vnu,vy,vkind=data;start=time.monotonic();selected={};grids={}
 for name,features in [('creste',x),('solo_geometria_controllo',nu)]:
  grid=[]
  for config in GRID:
   folds=[]
   for fold,held in enumerate(protocol['cv_folds'],1):
    held=set(held);fitix=np.array([not held.intersection(r['parents']) for r in tr]);evix=np.array([set(r['parents'])<=held for r in tr]);assert not np.any(fitix&evix)
    parents_fit={f for k,r in enumerate(tr) if fitix[k] for f in r['parents']};parents_ev={f for k,r in enumerate(tr) if evix[k] for f in r['parents']};assert not parents_fit&parents_ev
    path=OUT/'fold_cache'/f'{name}_leaves{config["max_leaf_nodes"]}_l2{config["l2_regularization"]}_fold{fold}.json'
    if path.exists():result=read(path)
    else:
     model=fit(features[fitix],y[fitix],kind[fitix],config)
     with threadpool_limits(limits=2):scores=model.decision_function(features[evix])
     curves=b.curves(y[evix],scores,kind[evix]);result=dict(fold=fold,config=config,fit_rows=int(fitix.sum()),evaluation_rows=int(evix.sum()),crossing_excluded=int((~fitix&~evix).sum()),curves=curves,worst_auc=min(curves['natural']['auc'],curves['processed']['auc']));write(path,result)
    folds.append(result);print(f'{name}: {config}, fold{fold}/3 | {(time.monotonic()-start)/60:.1f}min',flush=True)
   grid.append(dict(config=config,folds=folds,mean_worst_auc=float(np.mean([f['worst_auc'] for f in folds]))))
  selected[name]=max(grid,key=lambda e:e['mean_worst_auc']);grids[name]=grid
 write(OUT/'training_cv_choice.json',dict(selected={n:r['config'] for n,r in selected.items()},grid=grids,selection_uses_validation=False))
 models={};results={};validation_scores={}
 for name,tx,ex in [('creste',x,vx),('solo_geometria_controllo',nu,vnu)]:
  model=fit(tx,y,kind,selected[name]['config']);models[name]=model
  with threadpool_limits(limits=2):s=model.decision_function(ex)
  ts=b.thresholds(s,vkind);profiles={cap:dict(threshold=t,errors=b.operating(vy,s,vkind,t)) for cap,t in ts.items()}
  for cap,p in profiles.items():
   for k in ['natural','processed']:assert p['errors'][k]['errors']<=int(float(cap)*p['errors'][k]['total'])
  results[name]=dict(config=selected[name]['config'],curves=b.curves(vy,s,vkind),profiles=profiles);validation_scores[name]=s
  np.savez_compressed(OUT/(name+'_validation.npz'),score=s,label=vy,kind=vkind,sample_id=np.asarray([r['sample_id'] for r in val]))
 with (OUT/'models.pkl').open('wb') as f:pickle.dump(dict(models=models,feature_names=b.NAMES,nuisance_names=b.NUISANCE,protocol_sha256=sha(OUT/'protocol.json')),f)
 write(OUT/'validation_results.json',results)
 baseline=read(b.OUT/'validation_results.json');lines=['# Detector: controlled linear/nonlinear comparison','','Same images, features, controls and finger folds. Only the classifier changes: small HistGradientBoosting trees,200 fixed iterations, no random early stopping. Training CV selects configurations; validation calibrates thresholds and measures performance. Test remains excluded.','', '| Model | Authentic AUC ↑ | Control AUC ↑ | Authentic EER ↓ | Control EER ↓ | Chimeras detected ↑ at5% profile | Authentic false alarms ↓ | Control false alarms ↓ |','|---|---:|---:|---:|---:|---:|---:|---:|']
 for label,r in [('Lineare, creste',baseline['creste']),('Nonlinear, ridge features',results['creste']),('Linear, geometry only',baseline['solo_geometria_controllo']),('Nonlinear, geometry only',results['solo_geometria_controllo'])]:
  c=r['curves'];e=r['profiles']['0.05']['errors'];lines.append(f'| {label} | {c["natural"]["auc"]:.4f} | {c["processed"]["auc"]:.4f} | {100*c["natural"]["eer"]:.2f}% | {100*c["processed"]["eer"]:.2f}% | {100*(1-e["chimera"]["error_rate"]):.2f}% | {100*e["natural"]["error_rate"]:.2f}% | {100*e["processed"]["error_rate"]:.2f}% |')
 lines+=['','Each model calibrates its threshold with the same rule and nominal cap per negative subtype; numerically identical thresholds are not compared across different score scales. Results use the threshold-calibration validation set, not an independent test. The geometry-only control uses the same CV/grid and is not the main detector.','', 'No new features, data or masks were added as model inputs. Footprint geometry remains a separate control. Transformed controls do not eliminate all fusion artifacts; a good score does not establish dual-identity recognition, physical realism or sensor robustness. Parameters were not selected on test or external databases.','', 'Standard classifier source: [HistGradientBoostingClassifier documentation](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html). Project protocol and features are documented with the linear baseline.']
 (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
 for path,h in {**hashes,**protocol['hashes']}.items():assert sha(ROOT/path)==h
 write(OUT/'completed.json',dict(no_test=True,no_new_features=True,source_hashes_unchanged=True,seconds=time.monotonic()-start));print('\n'.join(lines[:10]),flush=True)

def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');a=parser.parse_args();data=prepare();checks();print('Cache and plan verified; nonlinear API checked on synthetic numbers only. No image fitting in these checks.',flush=True)
 if a.run:run(data)
 else:print('Ready. --run executes CV and classifier fitting; no test.',flush=True)
if __name__=='__main__':main()
