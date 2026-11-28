"""Additional paired overlap-ablation seeds43/44. Default preflight; user --train."""
import argparse, copy, random, json
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
import numpy as np
import torch
import ferrara_overlap_ablation as a
ROOT=a.ROOT;OUT=ROOT/'outputs/networks/multiseed_overlap_ablation_v1';SEEDS=[43,44];REFERENCE=ROOT/'outputs/networks/ferrara_overlap_ablation_v1'
def seed_all(seed):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 if torch.backends.mps.is_available():torch.mps.manual_seed(seed)
def recipes(data,seed):
 rng=random.Random(seed);pools={f:[] for f in data.train_fingers}
 for i,r in enumerate(data.manifest):
  if r['status']=='generated':
   for side in ['a','b']:pools[int(r['finger_'+side])].append((i,side))
 cycle=[];plan=[]
 for step in range(18000):
  samples=[]
  for j in range(8):
   if not cycle:cycle=data.train_fingers.copy();rng.shuffle(cycle)
   first=cycle.pop();i,side=rng.choice(pools[first]);r=data.manifest[i];donora,donorb=int(r['finger_a']),int(r['finger_b']);samples.append(dict(case_index=i,anchor_balanced_finger=first,anchor_side=side,donors=[donora,donorb],augmentation_seed=rng.randrange(2**31-2000)))
  donors=sorted({f for r in samples for f in r['donors']});others=[f for f in data.train_fingers if f not in donors];refs=donors+rng.sample(others,8);rng.shuffle(refs);plan.append(dict(samples=samples,references=[dict(finger=f,scan=rng.randrange(5,9),seed=rng.randrange(2**31)) for f in refs]))
 return plan

def report():
 results={'42':a.read(REFERENCE/'completed.json')}
 for seed in SEEDS:results[str(seed)]=a.read(OUT/f'seed_{seed}/completed.json')
 lines=['# Ablation overlap: tre seed appaiati — validation','','Seed42 completed; new repeats43/44.18,000 updates per version, no early stopping. Only overlap coefficient0.5 versus0 differs within each pair; pure-region supervision and identity loss remain active in both. No test or fusion.','', '| Seed | Version | Best step | Exact-pair Rank1 ↑ | Best mean overlap ↓ | Best assigned pure-region mass ↑ | Final18000 Rank1 ↑ |','|---|---|---:|---:|---:|---:|---:|']
 for seed,arms in results.items():
  for arm,r in arms.items():
   m=r['best'];lines.append(f'| {seed} | {arm} | {r["best_step"]} | {m["percent_rank1"]:.2f}% | {m["attention"]["mean_overlap"]:.4f} | {100*m["attention"]["mean_assigned_pure_mass"]:.2f}% | {r["final"]["summary"]["percent_rank1"]:.2f}% |')
 aggregate={}
 for label,getter in [('best_rank1_percent',lambda r:r['best']['percent_rank1']),('final18000_rank1_percent',lambda r:r['final']['summary']['percent_rank1']),('best_mean_overlap',lambda r:r['best']['attention']['mean_overlap']),('final18000_mean_overlap',lambda r:r['final']['summary']['attention']['mean_overlap'])]:
  on=np.array([getter(arms['con_penalita']) for arms in results.values()]);off=np.array([getter(arms['senza_penalita']) for arms in results.values()]);delta=on-off
  stats=lambda x:dict(mean=float(x.mean()),sample_sd=float(x.std(ddof=1)),per_seed=x.tolist())
  aggregate[label]=dict(with_penalty=stats(on),without_penalty=stats(off),paired_difference=stats(delta))
 lines+=['','## Riassunto sui tre seed','','| Measure | With penalty, mean ± SD | Without penalty, mean ± SD | Paired difference with − without |','|---|---:|---:|---:|']
 for label,v in aggregate.items():
  cells=[f'{v[k]["mean"]:.4f} ± {v[k]["sample_sd"]:.4f}' for k in ['with_penalty','without_penalty','paired_difference']];lines.append('| '+label+' | '+' | '.join(cells)+' |')
 lines+=['','Best and fixed-budget final results are distinct. Best checkpoints use the same validation set: development estimates. Report all seeds without favorable-seed selection. Three seeds measure training variability, not statistical superiority or test generalization. Examples share fingers/acquisitions. No test-guided choices, fusion or new external access. MPS does not guarantee bitwise reproducibility.']
 a.t.base.jsonwrite(OUT/'results.json',dict(results=results,aggregate=aggregate));(OUT/'REPORT.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines[:14]),flush=True)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--train',action='store_true');args=p.parse_args();torch.set_num_threads(4);a.t.cv2.setNumThreads(1);OUT.mkdir(exist_ok=True)
 old=a.read(REFERENCE/'protocol.json')
 for path,h in old['hashes'].items():assert a.t.base.sha(ROOT/path)==h,path
 data=a.t.Data();data.verify_cases(full=False);assert recipes(data,42)==a.read(REFERENCE/'sampling_plan.json')
 deps=[Path(__file__),Path(a.__file__),Path(a.t.__file__),Path(a.t.dual.__file__),Path(a.t.base.__file__),REFERENCE/'protocol.json',REFERENCE/'completed.json',REFERENCE/'preflight.json']
 protocol=dict(seeds=SEEDS,reference_seed=42,config=copy.deepcopy(a.CONFIG),policy='Change model and sampling seeds across pairs; preserve same initial weights, full sampling/augmentation plan and budget within each pair. No test/fusion. Report all seeds, best and final18000 separately.',hashes={**data.hashes,**{str(p.relative_to(ROOT)):a.t.base.sha(p) for p in deps}},torch_version=torch.__version__)
 a.freeze(OUT/'protocol.json',protocol);checks={};signatures={};plans={}
 for seed in SEEDS:
  folder=OUT/f'seed_{seed}';folder.mkdir(exist_ok=True);plan=recipes(data,seed);a.freeze(folder/'sampling_plan.json',plan);plans[seed]=plan
  a.seed=lambda seed=seed:seed_all(seed);check=a.checks(data,plan);signatures[seed]=check['initial_state_signature'];checks[str(seed)]=check
 assert len(set(signatures.values()))==2 and all(v!=a.read(REFERENCE/'preflight.json')['initial_state_signature'] for v in signatures.values())
 a.t.base.jsonwrite(OUT/'preflight.json',dict(seeds=checks,seed42_plan_matches=True,no_training_updates=True));print('CHECKS43/44 PASSED: equal weights/samples within pairs, distinct seeds, symmetric loss, zero updates.',flush=True)
 if not args.train:return
 if not torch.backends.mps.is_available():raise RuntimeError('MPS unavailable: launch from the Mac Terminal.')
 data.verify_cases(full=True)
 for seed in SEEDS:
  a.OUT=OUT/f'seed_{seed}';a.CONFIG=copy.deepcopy(protocol['config']);a.CONFIG.update(seed=seed,initialization=f'from scratch paired seed{seed}; no previous weights');a.seed=lambda seed=seed:seed_all(seed)
  a.freeze(a.OUT/'protocol.json',dict(parent_protocol_sha256=a.t.base.sha(OUT/'protocol.json'),config=a.CONFIG,initial_signature=signatures[seed],plan_sha256=a.t.base.sha(a.OUT/'sampling_plan.json')));ph=a.t.base.sha(a.OUT/'protocol.json')
  for arm,coefficient in a.CONFIG['arms'].items():
   print(f'\nSEED {seed} — {arm} —18,000 updates',flush=True);a.train(arm,coefficient,data,plans[seed],ph,signatures[seed],'mps')
  # Parent report hard-codes seed42: generate an explicitly corrected copy, leaving parent file unchanged.
  a.report();p=a.OUT/'REPORT.md';p.write_text(p.read_text().replace('primo seed',f'seed{seed}').replace('seed42',f'seed{seed}'))
 report()
 for path,h in protocol['hashes'].items():assert a.t.base.sha(ROOT/path)==h,path
 a.t.base.jsonwrite(OUT/'completed.json',dict(all_four_trainings_completed=True,seeds=SEEDS,reference_seed=42,no_test=True,no_fusion=True,hashes_unchanged=True))
if __name__=='__main__':main()
