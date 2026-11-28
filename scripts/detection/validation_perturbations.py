"""Paired negative-only validation interventions, frozen CNN/threshold, no fitting."""
import json, time
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
import numpy as np
import cv2
import torch
from PIL import Image, ImageDraw, ImageOps
import image_cnn as c
import baseline_ml as b
ROOT=b.ROOT;OUT=ROOT/'outputs/rilevatore_perturbazioni_validation_v1'
CONTRAST=[.75,.5];RETENTION=[.85,.7];ANGLES=[0,90,180,270]
VARIANTS=['baseline','contrasto_075','contrasto_050']+[f'ritaglio_{int(r*100):02d}_{a}' for r in RETENTION for a in ANGLES]
def read(p):return b.read(p)
def sha(p):return b.sha(p)
def write(p,x):b.write(p,x)
def transform(raw,variant,fg=None):
 if variant=='baseline':return raw.copy(),1.
 if variant.startswith('contrasto'):
  factor=.75 if variant.endswith('075') else .5
  return np.clip(255-factor*(255-raw.astype('float32')),0,255).round().astype('uint8'),1.
 _,level,angle=variant.split('_');ret=float(level)/100;angle=np.deg2rad(float(angle));fg=(c.preprocess(raw)[0].numpy()[0]!=0) if fg is None else fg
 if not fg.any():return raw.copy(),0.
 yy,xx=np.indices(raw.shape);projection=xx*np.cos(angle)+yy*np.sin(angle);cut=np.quantile(projection[fg],1-ret);keep=projection>=cut
 return np.where(keep,raw,255).astype('uint8'),float((keep&fg).sum()/fg.sum())

def main():
 start=time.monotonic();torch.set_num_threads(1);cv2.setNumThreads(1);OUT.mkdir(exist_ok=True);(OUT/'cache').mkdir(exist_ok=True)
 data=c.Data();specs=[s for s in data.validation_specs() if s['label']==0];assert len(specs)==2962
 val=read(c.OUT/'best_validation.json');assert val['step']==4000;t=val['metrics']['profiles']['0.05']['threshold'];deps=[Path(__file__),Path(c.__file__),c.OUT/'protocol.json',c.OUT/'best.pt',c.OUT/'best_validation.json',c.OUT/'best_validation_scores.npz',b.SOURCE/'validation/manifest.json']
 protocol=dict(scope='Negative-only original/processed validation images; fixed CNN4000 and nominal5% validation threshold. No training, test/external data, recalibration or model selection.',threshold=t,contrast_factors=CONTRAST,contrast_definition='Compress ridge contrast toward white:255-factor*(255-pixel), including all pixels; white background stays255. No geometry change.',crop_retention=RETENTION,crop_directions=ANGLES,crop_definition='White out one side of a line at quantile of baseline automatic CNN foreground; keep85/70% of that baseline foreground, no resize/recenter. Four opposite cardinal directions reported individually and averaged.',baseline='Recomputed on same device/batch pipeline, checked against stored validation scores; primary transitions relative to this recomputed baseline.',precision='Float16 quantization identical to training via frozen image-only preprocess; near-threshold flips within0.0002 flagged as numerical-ambiguous.',limitations='Exploratory development diagnostic; no positive/chimera interventions, no causal claim about external domains, no iid significance.',hashes={str(p.relative_to(ROOT)):sha(p) for p in deps})
 b.freeze(OUT/'protocol.json',protocol);device='mps' if torch.backends.mps.is_available() else 'cpu';model=c.Net().eval().to(device);state=torch.load(c.OUT/'best.pt',map_location='cpu',weights_only=False);assert state['step']==4000;model.load_state_dict(state['model']);del state
 with np.load(c.OUT/'best_validation_scores.npz') as z:stored=dict(zip(z['sample_id'].tolist(),z['score'].tolist()))
 identity,fr=transform(data.raw('validation',specs[0]['kind'],specs[0]['index'])[0],'baseline');assert fr==1
 score_rows=[];retained_rows=[];active_rows=[];valid_rows=[]
 for starti in range(0,len(specs),8):
  chunk=specs[starti:starti+8];dest=OUT/'cache'/f'batch_{starti:05d}.npz'
  if dest.exists():
   with np.load(dest) as z:sc=z['scores'];ret=z['retained'];active=z['active'];valid=z['valid']
  else:
   inputs=[];ret=[];active=[];valid=[]
   for spec in chunk:
    raw,_=data.raw('validation',spec['kind'],spec['index']);baseline,_=c.preprocess(raw);fg=baseline.numpy()[0]!=0
    for variant in VARIANTS:
     modified,fraction=transform(raw,variant,fg);tensor,ok=c.preprocess(modified);inputs.append(tensor);ret.append(fraction);active.append(int((tensor.numpy()!=0).sum()));valid.append(ok)
   scores=[]
   with torch.inference_mode():
    for k in range(0,len(inputs),32):scores.append(model(torch.stack(inputs[k:k+32]).to(device)).cpu().numpy())
   sc=np.concatenate(scores).astype(np.float64).reshape(len(chunk),len(VARIANTS));ret=np.asarray(ret).reshape(sc.shape);active=np.asarray(active).reshape(sc.shape);valid=np.asarray(valid).reshape(sc.shape);tmp=dest.with_suffix('.tmp')
   with tmp.open('wb') as f:np.savez_compressed(f,scores=sc,retained=ret,active=active,valid=valid)
   tmp.replace(dest)
  expected=np.asarray([stored[s['sample_id']] for s in chunk]);np.testing.assert_allclose(sc[:,0],expected,atol=2e-4,rtol=2e-4)
  score_rows.extend(sc);retained_rows.extend(ret);active_rows.extend(active);valid_rows.extend(valid)
  if starti%160==0:print(f'Perturbazioni validation {min(starti+8,len(specs))}/{len(specs)} base images | {(time.monotonic()-start)/60:.1f}min',flush=True)
 scores=np.asarray(score_rows);retained=np.asarray(retained_rows);active=np.asarray(active_rows);valid=np.asarray(valid_rows);assert scores.shape==(2962,11)
 kinds=np.asarray(['natural' if s['kind']=='natural' else 'processed' for s in specs]);ids=np.asarray([s['sample_id'] for s in specs]);base=scores[:,0];baseline_wrong=base>=t;results={}
 for col,variant in enumerate(VARIANTS):
  results[variant]={}
  for kind in ['natural','processed']:
   ix=kinds==kind;before=baseline_wrong[ix];after=scores[ix,col]>=t;new=(~before)&after;lost=before&(~after);near=(np.abs(base[ix]-t)<2e-4)|(np.abs(scores[ix,col]-t)<2e-4)
   results[variant][kind]=dict(total=int(ix.sum()),false_alarms=int(after.sum()),rate=float(after.mean()),new_false_alarms=int(new.sum()),resolved_false_alarms=int(lost.sum()),originally_correct=int((~before).sum()),new_false_alarm_rate_among_originally_correct=float(new.sum()/max((~before).sum(),1)),median_score_change=float(np.median(scores[ix,col]-base[ix])),median_active_area_ratio=float(np.median(active[ix,col]/np.maximum(active[ix,0],1))),median_retained_baseline_foreground=float(np.median(retained[ix,col])),blank_inputs=int((~valid[ix,col]).sum()),near_threshold_transitions=int(((new|lost)&near).sum()))
 aggregate={}
 for level in RETENTION:
  keys=[f'ritaglio_{int(level*100):02d}_{a}' for a in ANGLES];aggregate[str(level)]={kind:{field:float(np.mean([results[key][kind][field] for key in keys])) for field in ['rate','new_false_alarms','resolved_false_alarms','median_score_change','median_active_area_ratio']} for kind in ['natural','processed']}
 write(OUT/'results.json',dict(variants=results,crop_mean_four_directions=aggregate,baseline_reference_false_alarms={kind:sum(stored[s['sample_id']]>=t for s,k in zip(specs,kinds) if k==kind) for kind in ['natural','processed']},max_baseline_score_replay_error=float(max(abs(base[i]-stored[s['sample_id']]) for i,s in enumerate(specs)))))
 np.savez_compressed(OUT/'scores.npz',scores=scores,kinds=kinds,sample_id=ids,variants=np.asarray(VARIANTS),retained=retained,active=active,valid=valid)
 # First three natural and processed images by frozen order, no outcome selection.
 selected=[i for kind in ['natural','processed'] for i in np.flatnonzero(kinds==kind)[:3]];show=['baseline','contrasto_050','ritaglio_70_0'];canvas=Image.new('RGB',(840,310*len(selected)),'white');draw=ImageDraw.Draw(canvas)
 for row,index in enumerate(selected):
  spec=specs[index];raw,_=data.raw('validation',spec['kind'],spec['index']);fg=c.preprocess(raw)[0].numpy()[0]!=0
  for j,variant in enumerate(show):
   pixels,_=transform(raw,variant,fg);im=ImageOps.contain(Image.fromarray(pixels).convert('RGB'),(260,240));canvas.paste(im,(j*280+(280-im.width)//2,row*310+30));draw.text((j*280+8,row*310+6),variant,fill='black');col=VARIANTS.index(variant);draw.text((j*280+8,row*310+275),f'score {scores[index,col]:.2f}; '+('FP' if scores[index,col]>=t else 'OK'),fill='red' if scores[index,col]>=t else 'black')
  draw.text((8,row*310+293),spec['sample_id'],fill='black')
 canvas.save(OUT/'examples.png')
 lines=['# Perturbazioni controllate — validation negativa','','CNN4000 and threshold frozen; only80 authentic images and2,882 monodonor controls. No training, test or external data accessed. Contrast and cropping varied separately, without combinations.','', '| Operation | Originals: false alarms ↓ | Controls: false alarms ↓ |','|---|---:|---:|']
 for vname in ['baseline','contrasto_075','contrasto_050']:lines.append(f'| {vname} | {100*results[vname]["natural"]["rate"]:.2f}% | {100*results[vname]["processed"]["rate"]:.2f}% |')
 for level in RETENTION:lines.append(f'| Area mantenuta{int(level*100)}%, media4 direzioni | {100*aggregate[str(level)]["natural"]["rate"]:.2f}% | {100*aggregate[str(level)]["processed"]["rate"]:.2f}% |')
 lines+=['','Four-direction mean: each image appears in four conditions, not four independent new trials. Individual counts, correct-to-error/error-to-correct transitions, score deltas and coverage are in JSON.','', 'Comparisons pair the same image/backend. Recomputed baseline is checked against saved scores; transitions within0.0002 of threshold are flagged for numerical precision. Thresholds are not adjusted to force matching counts.','', 'Operations change pixels before preprocessing; observed effects include subsequent segmentation/normalization. They do not identify a causal CNN layer. Reduced contrast may remove foreground: fewer false alarms do not automatically imply robustness if signal disappears. Cropping retains a fraction of estimated original foreground, without enlargement or recentering.','', 'Negative-only stress does not measure chimera sensitivity under the same perturbations. It does not guarantee that future augmentation improves the overall trade-off. No automatic causal interpretation of external errors or iid significance claim.','', 'Examples are the first three authentic/control images in the frozen list, not selected by outcome.','', '![Esempi](esempi.png)']
 (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
 for path,h in protocol['hashes'].items():assert sha(ROOT/path)==h,path
 write(OUT/'integrity.json',dict(model_and_sources_unchanged=True,no_training=True,no_threshold_changes=True,validation_only=True,base_images=2962,conditions=11,forward_images=32582,seconds=time.monotonic()-start,device=device));print('\n'.join(lines[:12]),flush=True)
if __name__=='__main__':main()
