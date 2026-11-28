"""Apply frozen validation rejection candidate; no test tuning/training/inference."""
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
import json, hashlib, random, time
import numpy as np
import ferrara_validation as v
ROOT=v.ROOT
VAL=ROOT/'outputs/open_set_targeted_rejection_validation_v1'
OUT=ROOT/'outputs/open_set_targeted_rejection_test_v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False))
def main():
 start=time.monotonic();OUT.mkdir(exist_ok=True)
 candidate=v.read(VAL/'frozen_candidate.json');name=candidate['method'];assert name=='MCC regionale + DualeOverlap' and candidate['selected_rule']=='gap_soft'
 development=v.read(VAL/'results.json')[name]
 baseline=next(e for e in development['candidates'] if e['rule']=='score_only')['profiles']['0.03']
 old=v.read(v.OUT/'validation_choices.json')[name]['selected']
 thresholds=dict(score_only_003=baseline['full_validation_threshold'],gap_soft_003=candidate['threshold_calibrated_on_full_validation'],original_score_only_005=old['profiles']['0.05']['threshold'])
 protocol=dict(candidate=candidate,thresholds=thresholds,scope='Retrospective supplemental test already used historically; no test tuning, no training/inference. Two rules fixed before reading test scores; old 5% rule contextual.',hashes={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),VAL/'frozen_candidate.json',VAL/'results.json',v.OUT/'validation_choices.json']})
 v.closed.freeze(OUT/'protocol.json',protocol)
 records=v.closed.rows('test');ids=v.read(v.closed.BASE['test']/'protocol.json')['fingers'];shuffled=list(ids);random.Random(42).shuffle(shuffled);groups=[sorted(shuffled[i:i+4]) for i in range(0,20,4)]
 truth=[];indices=[];enabled=[];raw=[];gaps=[];qids=[];turns=[];hashes={};pi,pj=np.triu_indices(16,1)
 for number,row in enumerate(records,1):
  q=row['query_id'];gp=ROOT/'outputs/ferrara_transfer_v2/native'/(q+'.npz');npth=v.closed.OUT/'test_inference/scores'/(q+'.npz')
  for p in (gp,npth):hashes[str(p.relative_to(ROOT))]=sha(p)
  with np.load(gp) as z:m=z['mcc']
  with np.load(npth) as z:d=z['dual']
  donors={int(row['finger_a']),int(row['finger_b'])}
  for turn,excluded in enumerate(groups):
   keep=[k for k,f in enumerate(ids) if f not in excluded];local=[ids[k] for k in keep];truth.append([f in donors for f in local]);qids.append(q);turns.append(turn)
   region=m[1:,keep];support=region.max(0,initial=0)
   gs=v.pair_scores(region,pi,pj,True)[None];ns=v.pair_scores(d[:,:,keep],pi,pj)[None]
   score,valid,tol=v.family_scores(v.closed.ingredients(gs,ns),candidate['ranking_config']);ix,en=v.proposals(score,valid,tol);ix=ix[0];indices.append(ix);enabled.append(en[0]);raw.append(support[ix]);margin=np.zeros(2)
   if len(region):
    for h,c in enumerate(ix):
     ri=int(region[:,c].argmax());other=np.delete(region[ri],c).max(initial=0);a=region[ri,c];margin[h]=(a-other)/max(a+other,1e-12)
   gaps.append(margin)
  if number%300==0:print(f'Test cached {number}/{len(records)}',flush=True)
 truth=np.asarray(truth,bool);indices=np.asarray(indices);enabled=np.asarray(enabled);raw=np.asarray(raw);gaps=np.asarray(gaps);turns=np.asarray(turns)
 assert len(truth)==7445 and [(truth.sum(1)==k).sum() for k in range(3)]==[237,2504,4704]
 results={}
 for rule,t in thresholds.items():
  conf=raw*np.maximum(gaps,0) if rule=='gap_soft_003' else raw
  results[rule]=dict(threshold=t,metrics=v.evaluate(truth,indices,enabled,conf,t),by_turn={str(k):v.evaluate(truth[turns==k],indices[turns==k],enabled[turns==k],conf[turns==k],t) for k in range(5)})
 # Reproduce the historical prediction protocol, before claiming any change.
 oldtest=v.read(ROOT/'outputs/open_set_ferrara_test_v1/results.json')[name]['profiles']['0.05']['test']
 assert results['original_score_only_005']['metrics']==oldtest
 write(OUT/'results.json',results);write(OUT/'hash_input.json',hashes)
 np.savez_compressed(OUT/'decisioni.npz',truth=truth,indices=indices,enabled=enabled,raw=raw,gaps=gaps,qids=np.asarray(qids),turns=turns)
 assert all(sha(ROOT/p)==h for p,h in {**hashes,**protocol['hashes']}.items())
 write(OUT/'integrity.json',dict(source_hashes_unchanged=True,old_test_profile_reproduced=True,training_updates=0,new_inference=0,test_tuning=False,query_turns=7445,seconds=time.monotonic()-start))
 lines=['# Rifiuto open set mirato — test supplementare','','Regional MCC + DualeOverlap, unchanged open-set Z-score configuration with geometric weight0.4. Rules/thresholds selected exclusively on validation and frozen before reading test scores. No training, inference or test adaptation. Test was previously observed in earlier experiments: supplementary retrospective evaluation, not a new independent holdout.','', '| Rejection | Unknowns accepted ↓ | One donor: exact response ↑ | Both donors: exact pair ↑ |','|---|---:|---:|---:|']
 labels=dict(original_score_only_005='Original rule,5% calibration cap',score_only_003='Score only,3% calibration cap',gap_soft_003='Score × margin,3% calibration cap')
 for rule in ['original_score_only_005','score_only_003','gap_soft_003']:
  m=results[rule]['metrics'];cells=[f'{m["0"]["any_wrong_id"]}/{m["0"]["queries"]} ({100*m["0"]["any_wrong_id"]/m["0"]["queries"]:.2f}%)']+[f'{m[k]["exact"]}/{m[k]["queries"]} ({100*m[k]["exact"]/m[k]["queries"]:.2f}%)' for k in ('1','2')];lines.append('| '+labels[rule]+' | '+' | '.join(cells)+' |')
 lines+=['','3%/5% is the validation calibration cap, not a test guarantee. The controlled comparison is between the two3% rows;5% is historical context. Outputs contain zero/one/two identities. Exact-one requires the genuine enrolled donor without intruders; exact-two requires the genuine pair.','', '7,445 query/round trials repeat1,489 chimeras across five reduced galleries and share fingers: not independent. No new test-derived selection or threshold. Complete results include errors per group/round.']
 (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines),flush=True)
if __name__=='__main__':main()
