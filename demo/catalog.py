"""Full test-set library, demo-only aliases and explicitly annotated guided cases."""
import csv, json, hashlib, shutil, time
from functools import lru_cache
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[1]))
from repository_paths import Path
import numpy as np
from PIL import Image
import engine as m
D=m.DEMO;ROOT=m.ROOT
@lru_cache(maxsize=1)
def registry():return m.READ(D/'data/library_v2.json')
@lru_cache(maxsize=1)
def maps():
 ids=m.catalog()[1]['fingers'];return {f:i+1 for i,f in enumerate(ids)},{i+1:f for i,f in enumerate(ids)}
def did(f):return maps()[0][int(f)]
def real(f):
 try:return maps()[1][int(f)]
 except (ValueError,KeyError,TypeError):raise ValueError('Unknown demo identity.')
def public(row):
 r={k:row[k] for k in ('id','label','kind','role','scan') if k in row}
 if 'finger' in row:r['identity']=did(row['finger'])
 if row.get('qid'):
  a=m.catalog()[0][row['qid']];r['donors']=[did(a['finger_a']),did(a['finger_b'])]
 if 'guide' in row:r['guide']=row['guide']
 return r

def build():
 started=time.monotonic();folders={k:D/'test_set'/k for k in ('chimeras','authentic','references')}
 for p in folders.values():p.mkdir(parents=True,exist_ok=True)
 rows,proto,groups=m.catalog();lib={};pixel_index={};checks_by_case={};det={}
 with np.load(ROOT/'outputs/detector_crop_test_v1/scores_test.npz') as z:det=dict(zip(z['sample_id'].tolist(),z['score'].tolist()))
 detection_threshold=m.READ(ROOT/'outputs/detector_crop_v1/crop/best_validation.json')['metrics']['profiles']['0.05']['threshold']
 for number,(q,row) in enumerate(rows.items(),1):
  token=f'C{number:04d}';dest=folders['chimeras']/(token+'.png');shutil.copyfile(ROOT/'outputs/generation/ferrara_test_fvc2002_v2'/row['image'],dest)
  truth={int(row['finger_a']),int(row['finger_b'])};checks=[]
  def record(label,correct,**details):checks.append(dict(check=label,correct=bool(correct),**details))
  record('detector_crop',det[q+'_chimera']>=detection_threshold)
  alien=next(f for f in proto['fingers'] if f not in truth);ordered=sorted(truth)
  for method in ('mcc','dual','fragments'):
   result=m.identify(q,method,'closed');record(f'closed_{method}',set(result['names'])==truth)
   for turn in range(5):
    result=m.identify(q,method,'open',turn);expected=truth&set(result['enrolled']);record(f'open_{method}_round{turn+1}',set(result['names'])==expected,enrolled_donors=len(expected))
   for scenario,claims,label in [('single',ordered[:1],'donor_a'),('single',ordered[1:],'donor_b'),('double',ordered,'both_donors'),('pair',ordered,'true_pair')]:
    result=m.verification(q,method,scenario,claims);record(f'verify_{method}_{label}',result['all_accepted'])
   for scenario,claims,label in [('single',[alien],'outsider'),('pair',[ordered[0],alien],'false_pair')]:
    result=m.verification(q,method,scenario,claims);record(f'verify_{method}_{label}',not result['all_accepted'])
  passed=sum(c['correct'] for c in checks);guide=dict(passed=passed,total=len(checks),all_pass=passed==len(checks),closed_dual=next(c['correct'] for c in checks if c['check']=='closed_dual'),detected=checks[0]['correct'])
  lib[token]=dict(id=token,label=f'Chimera {number:04d}',kind='chimera',role='query',qid=q,file=str(dest.relative_to(D)),scan=int(row['scan']),guide=guide)
  checks_by_case[token]=checks
  with Image.open(dest) as im:pixel_index[m.pixel_key(im)]=dict(lib[token])
  if number%300==0:print(f'Preparing test library {number}/{len(rows)}',flush=True)
 original_rows=list(csv.DictReader((ROOT/'data/protocol_a_v1/images.csv').open()))
 for row in original_rows:
  if row['split']!='test' or row['active']!='1':continue
  finger=int(row['finger']);scan=int(row['scan']);role='authentic' if scan<=4 else 'reference';token=f'{"A" if scan<=4 else "R"}{did(finger):02d}_{scan:02d}';dest=folders['authentic' if scan<=4 else 'references']/(token+'.png')
  with Image.open(ROOT/row['path']) as im:im.convert('L').save(dest)
  lib[token]=dict(id=token,label=f'ID {did(finger):02d} · acquisition {scan}',kind='natural',role=role,finger=finger,scan=scan,qid=None,file=str(dest.relative_to(D)))
  with Image.open(dest) as im:pixel_index[m.pixel_key(im)]=dict(lib[token])
 chimeras=[r for r in lib.values() if r['kind']=='chimera'];ranked=sorted(chimeras,key=lambda r:(-r['guide']['passed'],r['id']));allgood=[r for r in ranked if r['guide']['all_pass']]
 def varied(candidates,n):
  picked=[];pairs=set()
  for r in candidates:
   q=rows[r['qid']];pair=tuple(sorted((q['finger_a'],q['finger_b'])))
   if pair in pairs:continue
   picked.append(r);pairs.add(pair)
   if len(picked)==n:break
  return picked
 recommended=varied(allgood or ranked,6);mixed=varied([r for r in ranked if not r['guide']['all_pass'] and r['guide']['closed_dual']],4);hard=varied([r for r in chimeras if not r['guide']['closed_dual']],3)
 guided=[r['id'] for r in recommended];mixids=[r['id'] for r in mixed];hardids=[r['id'] for r in hard]
 for r in chimeras:r['featured']='recommended' if r['id'] in guided else 'mixed' if r['id'] in mixids else 'challenging' if r['id'] in hardids else None
 guide=dict(policy='Illustrative selection after examining frozen predictions. Not a representative sample, not a new benchmark, no model/threshold changes.',checks='37 checks: crop detector,3 closed methods,15 open method/round combinations,12 true donor claims,3 outsider claims and3 false pair claims. Outsider is the first enrolled identity outside the true pair.',recommended=guided,mixed=mixids,challenging=hardids,all_checks_pass_count=len(allgood),cases={k:checks_by_case[k] for k in guided+mixids+hardids})
 for r in lib.values():
  if r['kind']=='natural':continue
  # Refresh upload entries with guide/featured metadata.
  with Image.open(D/r['file']) as im:pixel_index[m.pixel_key(im)]=dict(r)
 m.detector.write(D/'data/library_v2.json',lib);m.detector.write(D/'data/image_index.json',pixel_index);m.detector.write(D/'data/guide_v2.json',guide);m.detector.write(D/'data/identity_map.json',[dict(demo_id=did(f),database_finger=f) for f in proto['fingers']])
 summaries=[]
 for label,tokens in [('Recommended',guided),('Mixed results',mixids),('Challenging',hardids)]:
  for token in tokens:
   r=lib[token];q=rows[r['qid']];summaries.append(dict(group=label,sample=token,donor_A=f'ID {did(q["finger_a"]):02d}',donor_B=f'ID {did(q["finger_b"]):02d}',guided_checks=f'{r["guide"]["passed"]}/{r["guide"]["total"]}'))
 with (D/'test_set/EXAMPLE_GUIDE.csv').open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(summaries[0]));writer.writeheader();writer.writerows(summaries)
 text=['# Demo example guide','','These are selected illustrative cases, not performance estimates. Models, thresholds and predictions are unchanged. “All checks” refers only to the37 explicitly listed guided checks, not every possible declaration or input.','', '| Group | Sample | True donors | Guided checks correct |','|---|---|---|---|']
 for row in summaries:text.append(f'| {row["group"]} | {row["sample"]} | {row["donor_A"]} + {row["donor_B"]} | {row["guided_checks"]} |')
 text+=['','Each chimera has its source acquisitions in authentic/ and gallery references in references/. File names use demo IDs01–20. For a “both pass” demonstration, explicitly choose the true donor IDs; arbitrary wrong claims should normally be rejected. Exact per-check results are in dati/guide_v2.json.','', f'Full library:1489 successfully generated chimeras,80 authentic query acquisitions,79 active gallery references.31 failed generations have no image and are not included. Same data and source/reference separation as the benchmark.']
 (D/'EXAMPLE_GUIDE.md').write_text('\n'.join(text)+'\n')
 (D/'test_set/README.txt').write_text('FULL DEMO TEST SET\n\nchimeras/:1489 generated Ferrara v2 query images.\nauthentic/:80 original donor acquisitions1–4.\nreferences/:79 gallery acquisitions5–8 (one duplicate excluded).\n\nAliases ID01–20 are display-only: no scores, models, identities or thresholds have changed.\nThe exact donor/reference associations are in ../data/library_v2.json and ../data/identity_map.json.\nEXAMPLE_GUIDE.csv lists explicitly selected presentation examples and the number of37 guided checks that match their expected outcomes.\n')
 m.detector.write(D/'data/build_v2.json',dict(chimeras=len(chimeras),authentic=80,references=79,aliases=20,all_checks_pass=len(allgood),seconds=time.monotonic()-started,no_training=True,no_inference=True,guide_uses_precomputed_detection=True));print('LIBRARY READY',dict(total=len(lib),all37correct=len(allgood),recommended=guided,mixed=mixids,challenging=hardids),flush=True)
if __name__=='__main__':
 build()
 import crop_authentic as ritaglia_autentiche
 ritaglia_autentiche.main()
