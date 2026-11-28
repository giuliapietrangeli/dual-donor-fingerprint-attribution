"""Descriptive external ROC comparison from saved scores only; no deployment threshold changes."""
import json, hashlib
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
import baseline_ml as b
ROOT=b.ROOT;OUT=ROOT/'outputs/detector_external_crop_roc_v1'
PARENTS={'precedente':ROOT/'outputs/detector_external_v1','crop':ROOT/'outputs/detector_external_crop_v1'}
CAPS=[.01,.03,.05,.10,.20]
def point(s,k,cap,negative):
 ts=[]
 for kind in (['natural','processed'] if negative=='both' else [negative]):
  neg=np.sort(s[k==kind]);budget=int(np.floor(cap*len(neg)));ts.append(float(np.nextafter(neg[-budget-1],np.inf)))
 t=max(ts);rates={kind:dict(count=int((s[k==kind]>=t).sum()),total=int((k==kind).sum()),rate=float((s[k==kind]>=t).mean())) for kind in ['chimera','natural','processed']}
 for kind in (['natural','processed'] if negative=='both' else [negative]):assert rates[kind]['count']<=int(np.floor(cap*rates[kind]['total']))
 return dict(descriptive_external_threshold=t,rates=rates)
def main():
 OUT.mkdir(exist_ok=True);files=[Path(__file__)]
 for parent in PARENTS.values():
  files += [parent/'protocol.json',parent/'completed.json']
  files += sorted(parent.glob('*/group_*/scores.npz'))
 protocol=dict(scope='Descriptive external ROC operating points from cached scores; not deployed calibration. No model fitting/inference or change to operational validation thresholds.',caps=CAPS,policy='For each negative type, smallest attainable conservative threshold respecting floor(cap*N) false positives, with ties kept together. Both uses max of separate thresholds. No interpolation or randomized decisions. Report achieved rates; low-FPR original estimates have only400 negatives per DB.',hashes={str(p.relative_to(ROOT)):b.sha(p) for p in files})
 b.freeze(OUT/'protocol.json',protocol);result={};fig,axes=plt.subplots(2,2,figsize=(11,8));lines=['# External ROC comparison: baseline and crop CNN','','Descriptive analysis of saved external scores. These thresholds do NOT replace validation operating thresholds. No training or new inference. Same cases/groups verified.','']
 for di,db in enumerate(['FVC2000_DB2_A','FVC2000_DB4_A']):
  result[db]={};reference=None
  for name,parent in PARENTS.items():
   chunks=[]
   for gi in range(1,6):
    with np.load(parent/db/f'group_{gi}'/'scores.npz') as z:chunks.append({k:z[k].copy() for k in ['score','kind','label','sample_id']})
   a={k:np.concatenate([q[k] for q in chunks]) for k in chunks[0]};identity=[(gi,str(sid)) for gi,q in enumerate(chunks,1) for sid in q['sample_id']]
   if reference is None:reference=(identity,a['kind'],a['label'])
   else:assert identity==reference[0] and np.array_equal(a['kind'],reference[1]) and np.array_equal(a['label'],reference[2])
   assert np.isfinite(a['score']).all();s=a['score'];k=a['kind'];result[db][name]={}
   for ni,negative in enumerate(['natural','processed','both']):
    points={str(cap):point(s,k,cap,negative) for cap in CAPS};entry=dict(points=points)
    if negative!='both':
     ix=(k=='chimera')|(k==negative);fpr,tpr,th=roc_curve(a['label'][ix],s[ix],drop_intermediate=False);entry['auc']=float(roc_auc_score(a['label'][ix],s[ix]));axes[di,ni].plot(fpr,tpr,label=f'{name} (AUC {entry["auc"]:.3f})');np.savez_compressed(OUT/f'{db}_{name}_{negative}_roc.npz',fpr=fpr,tpr=tpr,threshold=th)
    result[db][name][negative]=entry
  lines += [f'## {db}','','| False-alarm constraint | Cap ↓ | Chimeras detected: baseline ↑ | Chimeras detected: crop ↑ | Achieved FP baseline / crop |','|---|---:|---:|---:|---|']
  for negative,label in [('natural','Authentic images'),('processed','Monodonor controls'),('both','Entrambe le categorie separatamente')]:
   for cap in CAPS:
    q=[result[db][n][negative]['points'][str(cap)]['rates'] for n in PARENTS];ach=[]
    for rates in q:
     cats=['natural','processed'] if negative=='both' else [negative];ach.append(' / '.join(f'{100*rates[x]["rate"]:.2f}%' for x in cats))
    lines.append(f'| {label} | {100*cap:g}% | {100*q[0]["chimera"]["rate"]:.2f}% | {100*q[1]["chimera"]["rate"]:.2f}% | {ach[0]} → {ach[1]} |')
  for ni,label in enumerate(['Authentic images','Monodonor controls']):
   ax=axes[di,ni];ax.set(title=f'{db} — {label}',xlabel='False alarms',ylabel='Chimeras detected',xlim=(0,.2),ylim=(0,1));ax.grid(alpha=.3);ax.legend(loc='lower right');ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1));ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
 fig.tight_layout();fig.savefig(OUT/'ROC.png',dpi=170);plt.close(fig)
 lines += ['','![ROC curves up to20% false alarms](ROC.png)','','## Limiti e interpretazione','','Descriptive thresholds use external labels only to inspect ROC at comparable false-alarm budgets. They are not validation-calibrated operational results or replacement operating thresholds. Values are admissible empirical maxima without tie interpolation. Common caps can yield slightly different achieved rates due to discreteness/ties. Under the double constraint, rates are authentic / controls. A few points or AUC do not establish whole-ROC dominance.','', '400 authentic images per DB:1% is only4 errors; repeated fingers and paired controls are dependent. Case aggregation does not create five independent replications. No significance test. Analysis follows diagnosis on these databases; validation operating thresholds remain unchanged.']
 b.write(OUT/'results.json',result);(OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
 for p,h in protocol['hashes'].items():assert b.sha(ROOT/p)==h,p
 b.write(OUT/'integrity.json',dict(cached_ids_matched=True,source_files_unchanged=True,no_training=True,no_inference=True,no_operational_threshold_changes=True))
 for db,r in result.items():
  print(db)
  for neg in ['natural','processed','both']:
   print(neg,[(cap,*[round(100*r[n][neg]['points'][str(cap)]['rates']['chimera']['rate'],2) for n in PARENTS]) for cap in [.01,.05,.1]])
if __name__=='__main__':main()
