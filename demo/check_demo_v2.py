"""Exhaustive cached replay for every offered chimera/method/round, plus guide checks."""
import json, time
import numpy as np
import engine as m
import catalog as lib

def main():
 start=time.monotonic();rows,proto,_=m.catalog();names=['mcc','dual','fragments'];counts={name:{str(k):dict(queries=0,exact=0,any_wrong_id=0) for k in range(3)} for name in names};closed={name:0 for name in names};verify={name:dict(donors=0,both=0,false_pairs=0,false_nonmatches=0) for name in names}
 thresholds=m.thresholds()
 for number,(q,row) in enumerate(rows.items(),1):
  donors={int(row['finger_a']),int(row['finger_b'])};ordered=sorted(donors)
  for method in names:
   r=m.identify(q,method);json.dumps(r,allow_nan=False);closed[method]+=int(set(r['names'])==donors)
   for turn in range(5):
    r=m.identify(q,method,'open',turn);json.dumps(r,allow_nan=False);expected=donors&set(r['enrolled']);c=counts[method][str(len(expected))];c['queries']+=1;c['exact']+=int(set(r['names'])==expected);c['any_wrong_id']+=int(bool(set(r['names'])-expected))
   r=m.verification(q,method,'double',ordered);json.dumps(r,allow_nan=False);verify[method]['donors']+=sum(c['accepted'] for c in r['checks']);verify[method]['both']+=int(r['all_accepted'])
   s,valid,tol=m.closed_scores(q,method);s=np.where(valid&np.isfinite(s),s,-3.);i,j=np.triu_indices(20,1);ix=[proto['fingers'].index(f) for f in ordered];truth=(i==ix[0])&(j==ix[1]);accepted=s>=thresholds[m.NAME[method]]['pair_threshold'];verify[method]['false_pairs']+=int((accepted&~truth).sum());verify[method]['false_nonmatches']+=int((~accepted&truth).sum())
  if number%300==0:print('Replay all methods',number,'/',len(rows),flush=True)
 expected=m.READ(m.ROOT/'outputs/ferrara_network_closed_set_v1/results.json');cs=m.choices()
 for method,value in closed.items():
  name=m.NAME[method];target=expected['test_baselines'][name]['ranks']['1'] if method=='mcc' else expected['test_fusions'][name][cs[name]['selected_family']]['ranks']['1'];assert value==target,(method,value,target)
 open_base=m.READ(m.ROOT/'outputs/open_set_ferrara_test_v1/results.json');target_mix=m.READ(m.ROOT/'outputs/open_set_targeted_rejection_test_v1/results.json')['gap_soft_003']['metrics']
 checks=m.READ(m.ROOT/'outputs/ferrara_network_verification_v1/results.json')
 for method in names:
  ref=target_mix if method=='dual' else open_base[m.NAME[method]]['profiles']['0.05']['test']
  for key,c in counts[method].items():
   for field,value in c.items():assert value==ref[key][field],(method,key,field,value,ref[key][field])
  r=checks[m.NAME[method]];assert verify[method]['donors']==r['finger']['0.01']['test']['donor_claims_accepted'];assert verify[method]['both']==r['finger']['0.01']['test']['both'];assert verify[method]['false_pairs']==r['pair']['test']['tutte']['false_matches'];assert verify[method]['false_nonmatches']==r['pair']['test']['tutte']['false_nonmatches']
 registry=lib.registry();assert len(registry)==1648;assert set(lib.maps()[0].values())==set(range(1,21))
 for token,r in registry.items():
  assert (m.DEMO/r['file']).exists(),token
  if r['kind']=='chimera':
   row=rows[r['qid']];assert all(f'A{lib.did(row["finger_"+side]):02d}_{int(row["scan"]):02d}' in registry for side in ['a','b'])
 result=dict(total_chimeras=1489,full_test_files=1648,all_display_aliases_consistent=True,closed_correct=closed,open_counts=counts,verification_counts=verify,all_replayed_counts_match_original_benchmark=True,no_training=True,no_new_matching=True,seconds=time.monotonic()-start)
 m.detector.write(m.DEMO/'data/verifica_v2.json',result);print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
