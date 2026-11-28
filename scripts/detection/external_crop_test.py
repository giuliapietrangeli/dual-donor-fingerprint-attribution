"""Frozen CNN detector transfer on two external DBs, original five groups each."""
import argparse, json, time, os
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
import cv2
import numpy as np
from PIL import Image
import torch
import image_cnn as c
import baseline_ml as b
import sys
ROOT=b.ROOT;SOURCE=ROOT/'outputs/generation/external_ferrara_v1';AUTH=ROOT/'outputs/external_authentic_v1';OUT=ROOT/'outputs/detector_external_crop_v1'; MODEL=ROOT/'outputs/detector_crop_v1/crop'; PARENT=MODEL.parent
sys.path.insert(0,str(ROOT/'scripts/generation'))
from generate_ferrara_train_validation import annotations

def read(p):return b.read(p)
def sha(p):return b.sha(p)
def write(p,x):b.write(p,x)
def prepare():
 OUT.mkdir(exist_ok=True);auth=read(AUTH/'protocol.json');generation=read(SOURCE/'completed.json');assert generation['attempts']==15200 and generation['frozen_inputs_unchanged'];parent=read(SOURCE/'protocol.json');assert parent['groups']=={n:d['groups'] for n,d in auth['databases'].items()}
 cnn=read(MODEL/'completed.json');best=read(MODEL/'best_validation.json');assert cnn['best']['step']==best['step']==3750 and cnn['protocol_hash']==sha(PARENT/'protocol.json');thresholds={cap:p['threshold'] for cap,p in best['metrics']['profiles'].items()}
 deps=[Path(__file__),Path(c.__file__),Path(b.__file__),Path(annotations.__code__.co_filename),Path(annotations.__globals__['generator'].__file__),MODEL/'best.pt',MODEL/'completed.json',PARENT/'protocol.json',MODEL/'best_validation.json',AUTH/'protocol.json',SOURCE/'protocol.json',SOURCE/'completed.json'];groups={}
 for name,db in auth['databases'].items():
  groups[name]={}
  for gi,ids in enumerate(db['groups'],1):
   p=SOURCE/name/f'group_{gi}'/'manifest.json';deps.append(p);rows=read(p);assert len(rows)==1520
   assert all({int(r['finger_a']),int(r['finger_b'])}<=set(ids) and 1<=int(r['scan'])<=4 for r in rows)
   generated=sum(r['status']=='generated' for r in rows);assert generated==generation['summary'][name][str(gi)]['generated'];natural=[r for r in db['images'] if r['finger'] in ids and r['scan']<=4];assert len(natural)==80;groups[name][str(gi)]=dict(fingers=ids,generated=generated,failures=1520-generated,natural=natural)
 protocol=dict(scope='Frozen CNN external detection only; no fitting, calibration, matcher, gallery or identity search. Same groups as external recognition, all successful generated images.',checkpoint_step=3750,thresholds=thresholds,main_profile='0.05',groups=groups,preprocessing='same image-only resize/pad/local normalization/float16 quantization as detector test; no augmentation',controls='same cropped sourceA and aligned/cropped sourceB, common mask reconstructed from frozen generation parameters with exact positive pixel check; no cut optimization',aggregation='Per-group rates, per-DB pooled counts and unweighted group mean separately; real/synthetic separate. EER descriptive, operating thresholds unchanged.',limits='Groups20 are reporting strata for a single-image detector, not a20-class gallery. Local finger numbers across DBs do not imply same identity. These data were used in other project tasks, not detector fitting.',hashes={str(p.relative_to(ROOT)):sha(p) for p in deps},source_hashes={r['path']:r['sha256'] for db in auth['databases'].values() for r in db['images'] if r['scan']<=4})
 b.freeze(OUT/'protocol.json',protocol)
 for path,h in protocol['source_hashes'].items():assert sha(ROOT/path)==h
 return protocol

def pixels(task):
 if task['kind']=='natural':
  r=task['row'];assert sha(ROOT/r['path'])==r['sha256'];return [(f'natural_{r["finger"]}_{r["scan"]}','natural',0,b.image(r['path']).astype('uint8'))]
 r=task['row'];folder=SOURCE/task['database']/f'group_{task["group"]}';path=folder/r['image'];assert sha(path)==r['image_sha256'];image=np.asarray(Image.open(path).convert('L'));a=b.image(r['source_a']);bb=b.image(r['source_b']);_,region=annotations(a,bb,image,r['generator_info']);common=region>0;aligned=cv2.warpAffine(bb,np.asarray(r['generator_info']['transform']),a.shape[::-1],borderValue=255)
 return [(r['query_id']+'_chimera','chimera',1,image),(r['query_id']+'_control_a','processed',0,np.where(common,a,255).astype('uint8')),(r['query_id']+'_control_b','processed',0,np.where(common,aligned,255).round().astype('uint8'))]

def infer(tasks,model,device):
 rows=[];inputs=[]
 for t in tasks:
  for sid,kind,label,image in pixels(t):
   tensor,valid=c.preprocess(c.resize_pad(image));inputs.append(tensor);rows.append(dict(sample_id=sid,kind=kind,label=label,foreground_valid=valid))
 scores=[]
 with torch.inference_mode():
  for k in range(0,len(inputs),32):scores.append(model(torch.stack(inputs[k:k+32]).to(device)).cpu().numpy())
 return rows,np.concatenate(scores).astype(np.float64)

def metrics(rows,scores,thresholds):
 y=np.asarray([r['label'] for r in rows]);kind=np.asarray([r['kind'] for r in rows]);profiles={cap:dict(threshold=t,errors=b.operating(y,scores,kind,t)) for cap,t in thresholds.items()}
 return dict(total=len(rows),blank_foreground=sum(not r['foreground_valid'] for r in rows),curves=b.curves(y,scores,kind),profiles=profiles)

def pooled(results,protocol):
 output={};lines=['# CNN detector: frozen external transfer','','Same checkpoint3750 and FVC2002 validation thresholds; no training or external recalibration. Five groups of20 fingers per database as in recognition. The detector receives one image without a gallery; groups support comparable reporting.','', '| Database | Chimeras detected ↑ | Authentic false alarms ↓ | Control false alarms ↓ | Authentic EER ↓ | Control EER ↓ |','|---|---:|---:|---:|---:|---:|']
 for name,groups in results.items():
  parts=[];rows=[]
  for gi in groups:
   with np.load(OUT/name/f'group_{gi}'/'scores.npz') as z:
    parts.append(z['score']);rows.extend(dict(sample_id=str(i),kind=str(k),label=int(y),foreground_valid=bool(v)) for i,k,y,v in zip(z['sample_id'],z['kind'],z['label'],z['foreground_valid']))
  s=np.concatenate(parts);overall=metrics(rows,s,protocol['thresholds']);overall['macro_group_rates']={cap:{kind:float(np.mean([g['profiles'][cap]['errors'][kind]['error_rate'] for g in groups.values()])) for kind in ['chimera','natural','processed']} for cap in protocol['thresholds']};output[name]=dict(groups=groups,overall=overall)
  e=overall['profiles']['0.05']['errors'];q=overall['curves'];lines.append(f'| {name} | {100*(1-e["chimera"]["error_rate"]):.2f}% | {100*e["natural"]["error_rate"]:.2f}% | {100*e["processed"]["error_rate"]:.2f}% | {100*q["natural"]["eer"]:.2f}% | {100*q["processed"]["eer"]:.2f}% |')
 old=read(ROOT/'outputs/detector_external_v1/results.json')
 lines+=['','## Direct comparison before/after crop augmentation','','Same images and groups; each network retains its FVC2002 validation threshold. No external calibration. Crop development was also motivated by diagnosis on these databases: this is a post-diagnosis comparison, not a new independent external confirmation.','','| Database | CNN | Chimeras detected ↑ | Authentic FP ↓ | Control FP ↓ | Control EER ↓ |','|---|---|---:|---:|---:|---:|']
 for name,result in output.items():
  for gi in results[name]:
   with np.load(OUT/name/f'group_{gi}'/'scores.npz') as a, np.load(ROOT/'outputs/detector_external_v1'/name/f'group_{gi}'/'scores.npz') as z:
    for key in ['sample_id','kind','label']:assert np.array_equal(a[key],z[key]),(name,gi,key)
  for label,m in [('Precedente',old[name]['overall']),('With crop',result['overall'])]:
   e=m['profiles']['0.05']['errors'];lines.append(f'| {name} | {label} | {100*(1-e["chimera"]["error_rate"]):.2f}% | {100*e["natural"]["error_rate"]:.2f}% | {100*e["processed"]["error_rate"]:.2f}% | {100*m["curves"]["processed"]["eer"]:.2f}% |')
 lines+=['','## Groups individuali','','| Database | Group | Generated/planned chimeras | Chimeras detected ↑ | Authentic false alarms ↓ | Control false alarms ↓ |','|---|---:|---:|---:|---:|---:|']
 for name,groups in results.items():
  for gi,g in groups.items():
   e=g['profiles']['0.05']['errors'];lines.append(f'| {name} | {gi} | {protocol["groups"][name][gi]["generated"]}/1520 | {100*(1-e["chimera"]["error_rate"]):.2f}% | {100*e["natural"]["error_rate"]:.2f}% | {100*e["processed"]["error_rate"]:.2f}% |')
 lines+=['','## Interpretazione e limiti','','The5% profile is a cap calibrated on FVC2002 validation, not a guarantee on external databases. No operating threshold uses external labels; EER describes the database ROC. Each group has80 authentic images and two controls per generated chimera; generation failures are separate and not replaced. Pooled counts and unweighted group means are reported separately in JSON.','', 'Control preparation matches the main test; masks construct controls only. The model receives image pixels. Good performance does not establish physical realism or donor recognition; not all blending artifacts are excluded. Real and synthetic databases are separate populations. Fingers, acquisitions and controls are correlated: no iid interval or general transfer guarantee. No1:1 verification or recognizer changes.']
 write(OUT/'results.json',output);(OUT/'REPORT.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines[:10]),flush=True)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');p.add_argument('--smoke',action='store_true');args=p.parse_args();torch.set_num_threads(1);cv2.setNumThreads(1);protocol=prepare();device='mps' if torch.backends.mps.is_available() else 'cpu';model=c.Net().eval().to(device);state=torch.load(MODEL/'best.pt',map_location='cpu',weights_only=False);assert state['step']==3750;model.load_state_dict(state['model']);del state
 # Check checkpoint/preprocessor lineage against saved validation logits.
 data=c.Data();specs=data.validation_specs();ss=[specs[0],specs[80],specs[82]]
 with torch.inference_mode():actual=model(torch.stack([data.tensor('validation',s)[0] for s in ss]).to(device)).cpu().numpy()
 with np.load(MODEL/'best_validation_scores.npz') as z:expected=dict(zip(z['sample_id'].tolist(),z['score'].tolist()))
 np.testing.assert_allclose(actual,[expected[s['sample_id']] for s in ss],atol=2e-4,rtol=2e-4);del data
 if args.smoke:
  start=time.monotonic();checked=[]
  for name,groups in protocol['groups'].items():
   g=groups['1'];r=next(r for r in read(SOURCE/name/'group_1/manifest.json') if r['status']=='generated');tasks=[dict(kind='natural',row=g['natural'][0]),dict(kind='triplet',database=name,group=1,row=r)];rows,s=infer(tasks,model,device);assert len(rows)==4 and np.isfinite(s).all();checked.append(name)
  write(OUT/'preflight.json',dict(validation_logits_replayed=True,external_controls_reconstructed_exactly=True,databases=checked,images=8,seconds=time.monotonic()-start,device=device,no_fitting=True));print('Checks passed on both databases:8 images, no fitting.',flush=True)
 if not args.run:return
 start=time.monotonic();results={};total_sources=14554+800;done=0
 for name,groups in protocol['groups'].items():
  results[name]={}
  for gi,g in groups.items():
   folder=OUT/name/f'group_{gi}';cache=folder/'batch_cache';cache.mkdir(parents=True,exist_ok=True);r=[r for r in read(SOURCE/name/f'group_{gi}'/'manifest.json') if r['status']=='generated'];tasks=[dict(kind='natural',row=x) for x in g['natural']]+[dict(kind='triplet',database=name,group=int(gi),row=x) for x in r];allrows=[];allscores=[]
   for k in range(0,len(tasks),16):
    cp=cache/f'batch_{k:05d}.npz';meta=cache/f'batch_{k:05d}.json'
    if cp.exists() and meta.exists():
     rows=read(meta)
     with np.load(cp) as z:s=z['score']
    else:
     rows,s=infer(tasks[k:k+16],model,device);write(meta,rows);temp=cp.with_suffix('.tmp')
     with temp.open('wb') as f:np.savez_compressed(f,score=s)
     temp.replace(cp)
    assert len(rows)==len(s);allrows.extend(rows);allscores.extend(s.tolist());done+=min(16,len(tasks)-k)
    if k%160==0:
     elapsed=time.monotonic()-start;print(f'{name} group{gi}: {min(k+16,len(tasks))}/{len(tasks)} cases | total{done}/{total_sources} | {elapsed/60:.1f}min elapsed | estimated remaining {elapsed/max(done,1)*(total_sources-done)/60:.1f}min',flush=True)
   s=np.asarray(allscores);assert len(allrows)==80+3*g['generated'];np.savez_compressed(folder/'scores.npz',score=s,label=np.asarray([r['label'] for r in allrows]),kind=np.asarray([r['kind'] for r in allrows]),sample_id=np.asarray([r['sample_id'] for r in allrows]),foreground_valid=np.asarray([r['foreground_valid'] for r in allrows]));result=metrics(allrows,s,protocol['thresholds']);results[name][gi]=result;write(folder/'results.json',result)
 pooled(results,protocol)
 for path,h in {**protocol['hashes'],**protocol['source_hashes']}.items():assert sha(ROOT/path)==h,path
 write(OUT/'completed.json',dict(no_training=True,no_external_calibration=True,checkpoint_step=3750,frozen_inputs_unchanged=True,total_images=sum(g['total'] for groups in results.values() for g in groups.values()),seconds=time.monotonic()-start,device=device))
if __name__=='__main__':main()
