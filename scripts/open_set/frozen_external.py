"""Cached external open-set transfer, frozen original and margin rejection rules."""
import argparse, json, sys, random, time, hashlib
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).parent))
import ferrara_validation as v
SOURCE=ROOT/'outputs/generation/external_ferrara_v1'
CLOSED=ROOT/'outputs/external_chimera_test_v1'
AUTH=ROOT/'outputs/external_authentic_v1'
OUT=ROOT/'outputs/open_set_external_v1'
BASE=['MCC globale','MCC regionale','DualeOverlap','MCC regionale + DualeOverlap']
STRICT='Score-only fusion (3% calibration)'
GAP='Mix punteggio × distacco (calibrazione3%)'
ALL=BASE+[STRICT,GAP]
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):v.closed.transfer.write(p,x)
def pairs(matrix,harmonic):
 a=matrix.reshape(-1,2,16)
 if not len(a):return np.zeros(120) if harmonic else np.full(120,-np.inf)
 i,j=np.triu_indices(16,1);x=a[:,0,i];y=a[:,1,j];xx=a[:,1,i];yy=a[:,0,j]
 if harmonic:
  first=np.divide(2*x*y,x+y,out=np.zeros_like(x),where=x+y>0);second=np.divide(2*xx*yy,xx+yy,out=np.zeros_like(xx),where=xx+yy>0)
 else:first=x+y;second=xx+yy
 return np.maximum(first,second).max(0).astype(np.float64)
def counts(truth,ix,en,conf,threshold):return v.evaluate(truth,ix,en,conf,threshold)
def add(metrics):
 return {str(k):{key:sum(m[str(k)][key] for m in metrics) for key in metrics[0][str(k)]} for k in range(3)}
def rates(m):return dict(fpir=m['0']['any_wrong_id']/m['0']['queries'],exact_one=m['1']['exact']/m['1']['queries'],exact_two=m['2']['exact']/m['2']['queries'])
def prepare():
 OUT.mkdir(exist_ok=True);closed=read(CLOSED/'completed.json');assert closed['groups']==10 and closed['generated_queries']==14554 and closed['no_external_tuning']
 choices=read(v.OUT/'validation_choices.json');candidate=read(ROOT/'outputs/open_set_targeted_rejection_validation_v1/frozen_candidate.json');development=read(ROOT/'outputs/open_set_targeted_rejection_validation_v1/results.json');assert candidate['selected_rule']=='gap_soft'
 assert choices[BASE[-1]]['selected']['config']==candidate['ranking_config']
 strict=next(e for e in development[BASE[-1]]['candidates'] if e['rule']=='score_only')['profiles']['0.03']['full_validation_threshold']
 databases=read(AUTH/'protocol.json')['databases'];groups={}
 for name,db in databases.items():
  groups[name]={}
  for gi,ids in enumerate(db['groups'],1):
   shuffled=list(ids);random.Random(42).shuffle(shuffled);excluded=[sorted(shuffled[k:k+4]) for k in range(0,20,4)];assert sorted(sum(excluded,[]))==sorted(ids)
   groups[name][str(gi)]=dict(ids=ids,excluded_groups=excluded)
 deps=[Path(__file__),Path(v.__file__),Path(v.closed.__file__),CLOSED/'protocol.json',CLOSED/'completed.json',SOURCE/'completed.json',AUTH/'protocol.json',v.OUT/'validation_choices.json',ROOT/'outputs/open_set_targeted_rejection_validation_v1/frozen_candidate.json',ROOT/'outputs/open_set_targeted_rejection_validation_v1/results.json']
 protocol=dict(numeric_precision='float64 pair arrays after native arithmetic, identical to original rejection implementation',scope='External cached open set; no new matching, inference, training or external calibration. Rules fixed from FVC2002 validation.',groups=groups,base_methods=BASE,main_base_profile='0.05',profiles=['0.01','0.05','0.1'],base_choices={n:choices[n]['selected'] for n in BASE},strict_threshold=strict,gap_threshold=candidate['threshold_calibrated_on_full_validation'],mix_config=candidate['ranking_config'],supplemental_methods=[STRICT,GAP],gallery='Five turns per original group:16 enrolled identities,4 excluded; recompute all ranks and score normalization on reduced gallery. Labels only for measurement, no calibration.',notes='3%/5% are FVC2002 validation calibration targets, not external guarantees. Same native and head scores reused; no closed-set pair scores simply filtered.',hashes={str(p.relative_to(ROOT)):sha(p) for p in deps})
 v.closed.freeze(OUT/'protocol.json',protocol);return protocol

def process(name,gi,group,protocol,limit=None):
 rows=[r for r in read(SOURCE/name/f'group_{gi}'/'manifest.json') if r['status']=='generated']
 if limit:rows=rows[:limit]
 truths=[];turns=[];qids=[];buffer={n:dict(ix=[],en=[],confidence=[]) for n in ALL};hashes={};i,j=np.triu_indices(16,1);ids=group['ids']
 for number,row in enumerate(rows,1):
  q=row['query_id'];paths=[CLOSED/name/f'group_{gi}'/kind/(q+'.npz') for kind in ('native','scores')]
  for p in paths:hashes[str(p.relative_to(ROOT))]=sha(p)
  with np.load(paths[0]) as z:assert str(z['image_sha256'].item())==row['image_sha256'];matrix=z['mcc']
  with np.load(paths[1]) as z:assert str(z['image_sha256'].item())==row['image_sha256'];dual=z['dual']
  for turn,excluded in enumerate(group['excluded_groups']):
   keep=[k for k,f in enumerate(ids) if f not in excluded];local=[ids[k] for k in keep];truths.append([f in (int(row['finger_a']),int(row['finger_b'])) for f in local]);turns.append(turn);qids.append(q)
   m=matrix[:,keep];d=dual[:,:,keep];support={'MCC globale':m[0],'MCC regionale':m[1:].max(0,initial=0),'DualeOverlap':d.max((0,1))}
   values={'MCC globale':np.where(np.minimum(m[0,i],m[0,j])>0,m[0,i]+m[0,j],0),'MCC regionale':pairs(m[1:],True),'DualeOverlap':pairs(d,False)}
   zg,_=v.closed.scaled(values['MCC regionale'][None],'Z-score');zn,_=v.closed.scaled(values['DualeOverlap'][None],'Z-score');w=protocol['mix_config']['geometry_weight'];mix=w*zg+(1-w)*zn
   for n in BASE:
    if n==BASE[-1]:scores=mix;valid=(values['MCC regionale'][None]>0)|np.isfinite(values['DualeOverlap'][None]);fallback=None;conf=support['MCC regionale']
    else:
     scores=values[n][None];positive=n.startswith('MCC');valid=scores>0 if positive else np.isfinite(scores);fallback=support[n][None] if positive else None;conf=support[n]
    ix,en=v.proposals(scores,valid,1e-7,fallback);ix=ix[0];en=en[0];c=conf[ix]
    buffer[n]['ix'].append(ix);buffer[n]['en'].append(en);buffer[n]['confidence'].append(c)
    if n==BASE[-1]:
     gap=np.zeros(2);region=m[1:]
     if len(region):
      for head,col in enumerate(ix):
       ri=int(region[:,col].argmax());a=region[ri,col];other=np.delete(region[ri],col).max(initial=0);gap[head]=(a-other)/max(a+other,1e-12)
     for label,confidence in [(STRICT,c),(GAP,c*np.maximum(gap,0))]:buffer[label]['ix'].append(ix);buffer[label]['en'].append(en);buffer[label]['confidence'].append(confidence)
  if number%300==0:print(f'{name} group{gi}: {number}/{len(rows)} cache lette',flush=True)
 truth=np.asarray(truths,bool);turns=np.asarray(turns);results={};saved=dict(truth=truth,turns=turns,qids=np.asarray(qids))
 for n,b in buffer.items():
  ix=np.asarray(b['ix']);en=np.asarray(b['en']);confidence=np.asarray(b['confidence'],dtype=np.float64)
  thresholds={cap:protocol['base_choices'][n]['profiles'][cap]['threshold'] for cap in protocol['profiles']} if n in BASE else {'0.03':protocol['strict_threshold'] if n==STRICT else protocol['gap_threshold']}
  profiles={}
  for cap,threshold in thresholds.items():profiles[cap]=dict(threshold=threshold,metrics=counts(truth,ix,en,confidence,threshold),by_turn={str(k):counts(truth[turns==k],ix[turns==k],en[turns==k],confidence[turns==k],threshold) for k in range(5)})
  results[n]=dict(profiles=profiles);saved[n+'_indices']=ix;saved[n+'_enabled']=en;saved[n+'_confidence']=confidence
 result=dict(generated_chimeras=len(rows),query_turns=len(truth),methods=results)
 if not limit:
  dest=OUT/name/f'group_{gi}';dest.mkdir(parents=True,exist_ok=True);write(dest/'results.json',result)
  with (dest/'decisioni.npz').open('wb') as f:np.savez_compressed(f,**saved)
 return result,hashes

def report(results,protocol):
 lines=['# Frozen external open set','','Cache only: no matching, inference, training or external calibration. Five20-finger groups per database; five rounds per group with16 enrolled/four withheld. FVC2002 validation rules/thresholds applied unchanged.','', '| Database | Method | Neither enrolled: FPIR ↓ | One enrolled: exact response ↑ | Both enrolled: exact pair ↑ |','|---|---|---:|---:|---:|']
 summary={}
 for name,groups in results.items():
  summary[name]=dict(groups=groups,overall={})
  for method in ALL:
   profiles={};caps=protocol['profiles'] if method in BASE else ['0.03']
   for cap in caps:
    pooled=add([g['methods'][method]['profiles'][cap]['metrics'] for g in groups.values()]);profiles[cap]=dict(metrics=pooled,rates=rates(pooled),macro_group_rates={key:float(np.mean([rates(g['methods'][method]['profiles'][cap]['metrics'])[key] for g in groups.values()])) for key in ['fpir','exact_one','exact_two']})
   summary[name]['overall'][method]=dict(profiles=profiles);m=profiles['0.05' if method in BASE else '0.03']['metrics'];cells=[f'{m["0"]["any_wrong_id"]}/{m["0"]["queries"]} ({100*m["0"]["any_wrong_id"]/m["0"]["queries"]:.2f}%)']+[f'{m[k]["exact"]}/{m[k]["queries"]} ({100*m[k]["exact"]/m[k]["queries"]:.2f}%)' for k in ['1','2']];lines.append('| '+name+' | '+method+' | '+' | '.join(cells)+' |')
 lines+=['','The first four rows per DB use the historical5% FVC2002 validation profile. Two supplementary rows use3% on the same validation: controlled comparison of stricter threshold versus support×margin confidence. Caps are NOT external guarantees. No recalibration to force compliance.','', 'Neither enrolled: FPIR is query/round fraction returning any identity. One enrolled: exactly that donor, no intruders. Both enrolled: precisely the genuine pair, neither rejected. Rates condition on successful generation; failures remain separate in generation reports.','', 'JSON includes all counts, historical1/5/10% profiles, round/group results, and unweighted group means separate from pooled ratios. Rounds/acquisitions are correlated; groups share domain/pipeline. No iid significance or generalization guarantee. Do not retrospectively choose a method/profile per DB. External application of previously selected rules, not new1:1 verification.']
 write(OUT/'results.json',summary);(OUT/'REPORT.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines[:18]),flush=True)

def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');a=parser.parse_args();protocol=prepare()
 # Numeric equivalence of vectorized regional pair scores, including head swap and empty regions.
 rng=np.random.default_rng(42);x=rng.random((6,2,16));i,j=np.triu_indices(16,1)
 for dtype in (np.float32,np.float64):
  for harmonic in [False,True]:
   z=x.astype(dtype);np.testing.assert_array_equal(pairs(z,harmonic),v.pair_scores(z,i,j,harmonic));np.testing.assert_array_equal(pairs(z[:,::-1],harmonic),pairs(z,harmonic))
 assert np.all(pairs(np.empty((0,2,16)),True)==0)
 write(OUT/'preflight.json',dict(vectorized_scores_match_original=True,head_swap_invariant=True,empty_region_handled=True,no_training=True,no_matching=True))
 if not a.run:print('Plan/checks completed; --run applies frozen rules to the caches.',flush=True);return
 start=time.monotonic();results={};hashes={}
 for name,groups in protocol['groups'].items():
  results[name]={}
  for gi,group in groups.items():
   result,h=process(name,int(gi),group,protocol);results[name][gi]=result;hashes.update(h);print(f'Completed {name} group{gi}/5 | {(time.monotonic()-start)/60:.1f}min',flush=True)
 assert sum(g['query_turns'] for db in results.values() for g in db.values())==72770
 report(results,protocol);write(OUT/'hash_cache.json',hashes)
 for p,h in {**hashes,**protocol['hashes']}.items():assert sha(ROOT/p)==h,p
 write(OUT/'final_integrity.json',dict(frozen_inputs_unchanged=True,generated_queries=14554,query_turns=72770,no_training=True,no_matching=True,no_inference=True,no_external_calibration=True,seconds=time.monotonic()-start))
if __name__=='__main__':main()
