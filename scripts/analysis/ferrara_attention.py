"""Frozen Ferrara DualeOverlap attention audit; no optimizer/training/tuning."""
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
import sys, json, hashlib, csv, time
import numpy as np
import cv2
from PIL import Image
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/networks'))
from dual_overlap import Dual
from training_support import as_tensor, pad
OUT=ROOT/'outputs/ferrara_attention_v1'
CK=ROOT/'outputs/networks/ferrara_v2_continuation/DualeOverlap/best.pt'
SOURCES={'validation':ROOT/'outputs/generation/ferrara_train_validation_v2/validation','test':ROOT/'outputs/generation/ferrara_test_fvc2002_v2'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False))
def summary(x):
 a=np.asarray(x);return dict(mean=float(a.mean()),median=float(np.median(a)),p05=float(np.quantile(a,.05)),p95=float(np.quantile(a,.95)),minimum=float(a.min()),maximum=float(a.max()))
def prepare(p):
 with Image.open(p) as im:a=np.asarray(im.convert('L'))
 h,w=a.shape;s=min(1.,320/max(h,w));a=cv2.resize(a,(round(w*s),round(h*s)),interpolation=cv2.INTER_AREA) if s<1 else a
 return a

def main():
 start=time.monotonic();OUT.mkdir(exist_ok=True)
 torch.set_num_threads(4);cv2.setNumThreads(1)
 device='mps' if torch.backends.mps.is_available() else 'cpu'
 records={s:[r for r in json.loads((p/'manifest.json').read_text()) if r['status']=='generated'] for s,p in SOURCES.items()}
 assert [len(records[s]) for s in SOURCES]==[1441,1489]
 examples=sorted(np.random.default_rng(20261120).choice(len(records['test']),5,replace=False).tolist())
 hashes={str(p.relative_to(ROOT)):sha(p) for p in [CK,Path(__file__)]+[p/'manifest.json' for p in SOURCES.values()]}
 protocol=dict(checkpoint=str(CK.relative_to(ROOT)),hashes=hashes,seed=20261120,example_query_ids=[records['test'][i]['query_id'] for i in examples],scope='Retrospective frozen attention diagnosis; no training, no selection or tuning. All generated validation/test cases.',mask_use='Validation provenance only after forward. Test has no stored donor annotation; no reconstruction attempted.',overlap='sum minimum of two spatial-softmax distributions; 0 disjoint,1 identical',preprocessing='Same 320 max-side resize and centered white pad as frozen evaluation; no augmentation',device=device)
 plan=OUT/'protocol.json'
 if plan.exists():assert json.loads(plan.read_text())==protocol
 else:write(plan,protocol)
 state=torch.load(CK,map_location='cpu',weights_only=False);assert state['step']==12000
 model=Dual().eval().to(device);model.load_state_dict(state['model'])
 assert not model.training
 allrows={};maps={};inputhash={}
 with torch.inference_mode():
  for split,rr in records.items():
   rows=[];ids=sorted({int(r[k]) for r in rr for k in ('finger_a','finger_b')});left,right=np.triu_indices(len(ids),1)
   for starti in range(0,len(rr),16):
    chunk=rr[starti:starti+16];pixels=[]
    for r in chunk:
     path=SOURCES[split]/r['image'];h=sha(path);assert h==r['image_sha256'];inputhash[str(path.relative_to(ROOT))]=h;pixels.append(prepare(path))
    emb,logits=model(torch.stack([as_tensor(a) for a in pixels]).to(device))
    weights=logits.flatten(2).softmax(-1).cpu().numpy();emb=emb.cpu().numpy();hh,ww=logits.shape[-2:];assert (hh,ww)==(10,10)
    for i,(r,a,w,e) in enumerate(zip(chunk,pixels,weights,emb)):
     entropy=-(w*np.log(np.maximum(w,1e-30))).sum(1);yy,xx=np.indices((hh,ww));centers=np.stack([w@xx.ravel(),w@yy.ravel()],1)
     cache=(ROOT/'outputs/networks/ferrara_v2_continuation/DualeOverlap/check_12000/validation_scores' if split=='validation' else ROOT/'outputs/ferrara_network_closed_set_v1/test_inference/scores')/(r['query_id']+'.npz')
     with np.load(cache) as z:scores=z['scores' if split=='validation' else 'dual']
     scores=scores.reshape(-1,2,len(ids))[0];ps=np.maximum(scores[0,left]+scores[1,right],scores[1,left]+scores[0,right]);j=int(ps.argmax());pred=[ids[left[j]],ids[right[j]]];truth=sorted([int(r['finger_a']),int(r['finger_b'])])
     row=dict(query_id=r['query_id'],finger_a=int(r['finger_a']),finger_b=int(r['finger_b']),overlap=float(np.minimum(w[0],w[1]).sum()),entropy_normalized=entropy.tolist(),effective_cells=np.exp(entropy).tolist(),centroid_distance_cells=float(np.linalg.norm(centers[0]-centers[1])),head_embedding_cosine=float(e[0]@e[1]),correct_pair=pred==truth,predicted_pair=pred,raw_same_top1=bool(scores[0].argmax()==scores[1].argmax()))
     if split=='validation':
      path=SOURCES[split]/r['annotation'];h=sha(path);assert h==r['annotation_sha256'];inputhash[str(path.relative_to(ROOT))]=h
      with np.load(path) as z:region=z['region']
      channels=[]
      for value in (1,2,3,0):
       mask=cv2.resize((region==value).astype('float32'),a.shape[::-1],interpolation=cv2.INTER_NEAREST)
       channels.append(pad(mask,fill=1 if value==0 else 0))
      small=F.interpolate(torch.from_numpy(np.stack(channels))[None],size=(hh,ww),mode='area')[0].numpy().reshape(4,-1)
      mass=w@small.T;direct=mass[0,0]+mass[1,1];swapped=mass[0,1]+mass[1,0];assignment=[0,1] if direct>=swapped else [1,0]
      row.update(mass_pure_a_b_blend_background=mass.tolist(),best_diagnostic_assignment=assignment,assigned_pure_mass=[float(mass[k,assignment[k]]) for k in (0,1)],both_assigned_mass_over_half=bool(all(mass[k,assignment[k]]>.5 for k in (0,1))))
      assert np.allclose(mass.sum(1),1,atol=1e-5)
     if split=='test' and starti+i in examples:maps[r['query_id']]=(pad(a),w.reshape(2,hh,ww),row)
     rows.append(row)
    if starti%320==0:print(f'{split}: {min(starti+16,len(rr))}/{len(rr)}',flush=True)
   allrows[split]=rows
 assert sum(r['correct_pair'] for r in allrows['validation'])==480
 assert sum(r['correct_pair'] for r in allrows['test'])==410
 results={}
 for s,rows in allrows.items():
  result=dict(total=len(rows),overlap=summary([r['overlap'] for r in rows]),overlap_correct=summary([r['overlap'] for r in rows if r['correct_pair']]),overlap_wrong=summary([r['overlap'] for r in rows if not r['correct_pair']]),effective_cells=summary([v for r in rows for v in r['effective_cells']]),centroid_distance_cells=summary([r['centroid_distance_cells'] for r in rows]),raw_same_top1=sum(r['raw_same_top1'] for r in rows),correct_pairs=sum(r['correct_pair'] for r in rows))
  if s=='validation':result.update(assigned_pure_mass=summary([v for r in rows for v in r['assigned_pure_mass']]),both_assigned_mass_over_half=sum(r['both_assigned_mass_over_half'] for r in rows),background_mass=summary([h[3] for r in rows for h in r['mass_pure_a_b_blend_background']]),blend_mass=summary([h[2] for r in rows for h in r['mass_pure_a_b_blend_background']]))
  results[s]=result
 write(OUT/'results.json',dict(summary=results,rows=allrows));write(OUT/'hash_input.json',inputhash)
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(5,4,figsize=(12,16))
 for rowidx,q in enumerate(protocol['example_query_ids']):
  a,w,row=maps[q];common=max(w.max(),1e-8)
  for col in range(4):
   ax=axes[rowidx,col];ax.imshow(a,cmap='gray',vmin=0,vmax=255);ax.axis('off')
   if col:
    heat=w[col-1] if col<3 else np.minimum(w[0],w[1]);heat=cv2.resize(heat,(320,320),interpolation=cv2.INTER_NEAREST)
    ax.imshow(heat,cmap='magma',vmin=0,vmax=common,alpha=.7)
   ax.set_title(['Chimera', 'Attention head1','Attention head2','Minimum of both maps'][col],fontsize=10)
  axes[rowidx,0].set_ylabel(q)
  axes[rowidx,0].text(0,-.04,f'{q}\nOverlap {row["overlap"]:.3f}; pair {"corretta" if row["correct_pair"] else "errata"}',transform=axes[rowidx,0].transAxes,fontsize=9,va='top')
 fig.suptitle('Five random test cases, fixed seed — shared color scale for both heads within each case\nNative10×10 maps enlarged without interpolation; color represents cell mass',fontsize=12);fig.tight_layout(rect=(0,0,1,.96));fig.savefig(OUT/'esempi_attenzione.png',dpi=140);plt.close(fig)
 assert all(sha(ROOT/p)==h for p,h in hashes.items())
 write(OUT/'integrity.json',dict(checkpoint_and_manifests_unchanged=True,training_updates=0,checkpoint_step=12000,cached_correct_counts_reproduced=True,elapsed_seconds=time.monotonic()-start))
 lines=['# Attention diagnostics — DualeOverlap on corrected Ferrara chimeras','','Validation-selected checkpoint: step12,000. No training, optimization or threshold change. Retrospective analysis of all generated chimeras.','', '| Group | Chimeras | Mean overlap ↓ | Median | 5th–95th percentile | Standalone network correct pairs ↑ |','|---|---:|---:|---:|---:|---:|']
 for s,d in results.items():
  o=d['overlap'];lines.append(f'| {s} | {d["total"]} | {o["mean"]:.3f} | {o["median"]:.3f} | {o["p05"]:.3f}–{o["p95"]:.3f} | {d["correct_pairs"]}/{d["total"]} |')
 v=results['validation'];lines+=['','## Come leggere i numeri','','Overlap sums the elementwise minimum of normalized attentions:0 means separate supports,1 identical maps. These are mass distributions, not percentages of overlapping pixels. There is no universal good-overlap threshold. The metric is head-permutation invariant.','',f'On validation, optimally assigning heads to donors for diagnosis only, mean mass on the assigned pure region is {v["assigned_pure_mass"]["mean"]:.3f}. In {v["both_assigned_mass_over_half"]}/{v["total"]} cases have both heads assigning over half their mass to their respective pure regions. Descriptive indicator, not a new recognition rule.', '',f'Massa media validation sullo sfondo: {v["background_mass"]["mean"]:.3f}; on the mixed band: {v["blend_mass"]["mean"]:.3f}. Pure regions use generator annotations; masks are never network inputs in this analysis. Test does not have the same saved annotations; only spatial-ground-truth-free measures are reported there.','', '## Esempi e limiti','','Five test cases randomly sampled with seed20261120 before inference, without favorable-outcome selection. Shared scale for both heads within a case; scales differ across cases. Native10×10 cells are enlarged without adding artificial detail.','', '![Cinque esempi](esempi_attenzione.png)','',"Attentions weight feature pooling; they are not pixel segmentations or causal explanations. Receptive fields are large: separate maps do not guarantee independent biometric information. This diagnostic alone does not isolate the penalty's causal effect; the controlled ablation is a separate stage. Pure-region supervision was already present during training.",'', 'Correct/incorrect overlap comparisons in JSON describe associations, not test-selected thresholds. Acquisitions share donors; percentiles describe observed cases rather than confidence intervals. No new generalization claim.','','## Riproduzione','','Script: `scripts/analysis/attenzioni_ferrara.py`, using the project interpreter. `protocollo.json` stores checkpoint/hash, example sample and procedure; `risultati.json` includes per-case measurements; `hash_input.json` records images/annotations; `integrita.json` records checks.']
 (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n');print(json.dumps(results,indent=2),flush=True)
if __name__=='__main__':main()
