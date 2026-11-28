"""Validation-only, frozen rankings, targeted open-set rejection development."""
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
import sys, json, hashlib, time
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).parent))
import ferrara_validation as v
OUT=ROOT/'outputs/open_set_targeted_rejection_validation_v1'
NAMES=['MCC regionale','MCC regionale + DualeOverlap','MCC regionale + Frammenti']
CAPS=[.01,.03,.05]
RULES=['score_only','gap_soft','gap_gate_005']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False))
def metrics(truth,ix,en,conf,t):return v.evaluate(truth,ix,en,conf,t)
def rates(m):return dict(fpir=m['0']['any_wrong_id']/m['0']['queries'],one=m['1']['exact']/m['1']['queries'],two=m['2']['exact']/m['2']['queries'])
def main():
 started=time.monotonic();OUT.mkdir(exist_ok=True)
 choices=v.read(v.OUT/'validation_choices.json')
 groups=v.read(ROOT/'outputs/open_set_mix_validation_v1/protocol.json')['excluded_groups']
 group={f:k for k,g in enumerate(groups) for f in g}
 plan=dict(scope='VALIDATION ONLY: no test data, no model training or new inference',methods=NAMES,ranking_configs={n:choices[n]['selected']['config'] for n in NAMES},rules=RULES,caps=CAPS,main_cap=.03,gate=.05,margin='candidate minus best other identity on the same region attaining candidate maximum, divided by their sum; all other enrolled identities compete, including the other proposed donor',soft='raw support times max(relative margin,0)',crossfit='15 unordered source-group keys. Fit thresholds on queries whose source groups are disjoint from held key, all turns held together. Common gallery and ranking configs already selected on validation; not independent validation of full pipeline.',selection='Among rules with OOF zero-donor FPIR<=3% and exact-two>=60%, maximize exact-one+exact-two counts; ties favor score_only then gap_soft then gate. If none qualifies, no recommendation.',source_hashes={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),v.OUT/'validation_choices.json',ROOT/'outputs/open_set_mix_validation_v1/protocol.json']})
 v.closed.freeze(OUT/'protocol.json',plan)
 records=v.closed.rows('validation');ids=v.read(v.closed.BASE['validation']/'protocol.json')['fingers']
 pi,pj=np.triu_indices(16,1)
 truth=[];qids=[];turns=[];keys=[];hashes={};proposal={n:[] for n in NAMES};enabled={n:[] for n in NAMES};raws={n:[] for n in NAMES};gaps={n:[] for n in NAMES}
 for number,row in enumerate(records,1):
  q=row['query_id'];gp=v.closed.OUT/'geometry/validation/native'/(q+'.npz');hashes[str(gp.relative_to(ROOT))]=sha(gp)
  with np.load(gp) as z:matrix=z['mcc'].copy()
  neural={}
  for name in v.closed.NEURAL:
   folder=v.read(v.closed.NIGHT/'completed.json')[name]['best_validation_folder'];p=ROOT/folder/'validation_scores'/(q+'.npz');hashes[str(p.relative_to(ROOT))]=sha(p)
   with np.load(p) as z:neural[name]=z['scores'].copy()
  donor=sorted([int(row['finger_a']),int(row['finger_b'])]);key=tuple(sorted({group[f] for f in donor}))
  for turn,excluded in enumerate(groups):
   keep=[k for k,f in enumerate(ids) if f not in excluded];local=[ids[k] for k in keep]
   t=[f in donor for f in local];truth.append(t);qids.append(q);turns.append(turn);keys.append(key)
   region=matrix[1:,keep];support=region.max(0,initial=0)
   gs=v.pair_scores(region,pi,pj,True)[None]
   for name in NAMES:
    if name=='MCC regionale':scores=gs;valid=scores>0;tol=1e-7;fallback=support[None]
    else:
     label=name.split(' + ')[1];ns=v.pair_scores(neural[label][:,:,keep],pi,pj)[None]
     scores,valid,tol=v.family_scores(v.closed.ingredients(gs,ns),choices[name]['selected']['config']);fallback=None
    ix,en=v.proposals(scores,valid,tol,fallback);ix=ix[0];en=en[0];raw=support[ix]
    margin=np.zeros(2)
    if len(region):
     for h,c in enumerate(ix):
      ri=int(region[:,c].argmax());other=np.delete(region[ri],c).max(initial=0);a=region[ri,c];margin[h]=(a-other)/max(a+other,1e-12)
    proposal[name].append(ix);enabled[name].append(en);raws[name].append(raw);gaps[name].append(margin)
  if number%300==0:print(f'Punteggi validation {number}/{len(records)}',flush=True)
 truth=np.asarray(truth,bool);turns=np.asarray(turns);unique=sorted(set(keys));assert len(unique)==15 and len(truth)==7205
 results={};arrays=dict(truth=truth,turns=turns,qids=np.asarray(qids))
 for name in NAMES:
  ix=np.asarray(proposal[name]);en=np.asarray(enabled[name]);raw=np.asarray(raws[name]);gap=np.asarray(gaps[name]);entries=[]
  # Baseline full-validation profile must exactly reproduce existing results.
  bm=metrics(truth,ix,en,raw,choices[name]['selected']['profiles']['0.05']['threshold'])
  assert bm==choices[name]['selected']['profiles']['0.05']['metrics'],name
  for rule in RULES:
   conf=raw if rule!='gap_soft' else raw*np.maximum(gap,0)
   active=en if rule!='gap_gate_005' else en&(gap>=.05)
   profiles={}
   for cap in CAPS:
    oof_conf=np.full(conf.shape,-np.inf);folds=[]
    for key in unique:
     held=set(key);fit=np.array([not held.intersection(k) for k in keys]);heldout=np.array([k==key for k in keys]);assert fit.any() and heldout.any()
     threshold=v.threshold(truth[fit],active[fit],conf[fit],cap)
     fm=metrics(truth[fit],ix[fit],active[fit],conf[fit],threshold);assert fm['0']['any_wrong_id']<=int(cap*fm['0']['queries'])
     # Center each held-out score at its training-only threshold. All decisions then use zero.
     oof_conf[heldout]=conf[heldout]-threshold
     folds.append(dict(held_source_groups=list(key),fit_queries=int(fit.sum()),heldout_queries=int(heldout.sum()),fit_zero_queries=fm['0']['queries'],threshold=threshold))
    assert np.isfinite(oof_conf).all()
    om=metrics(truth,ix,active,oof_conf,0.)
    full_threshold=v.threshold(truth,active,conf,cap);full=metrics(truth,ix,active,conf,full_threshold)
    profiles[str(cap)]=dict(oof=om,oof_rates=rates(om),full_validation=full,full_validation_rates=rates(full),full_validation_threshold=full_threshold,folds=folds,by_turn={str(k):metrics(truth[turns==k],ix[turns==k],active[turns==k],oof_conf[turns==k],0.) for k in range(5)})
   entries.append(dict(rule=rule,profiles=profiles))
  valid=[e for e in entries if e['profiles']['0.03']['oof_rates']['fpir']<=.03 and e['profiles']['0.03']['oof_rates']['two']>=.60]
  selected=max(valid,key=lambda e:sum(e['profiles']['0.03']['oof'][str(k)]['exact'] for k in (1,2))) if valid else None
  results[name]=dict(original_full_validation_005=bm,candidates=entries,selected_rule=selected['rule'] if selected else None)
  arrays[name+'_indices']=ix;arrays[name+'_enabled']=en;arrays[name+'_raw']=raw;arrays[name+'_gap']=gap
 write(OUT/'results.json',results);write(OUT/'hash_input.json',hashes);np.savez_compressed(OUT/'cache_diagnostica.npz',**arrays)
 # Inputs read for validation only; verify unchanged after analysis.
 assert all(sha(ROOT/p)==h for p,h in {**hashes,**plan['source_hashes']}.items())
 write(OUT/'integrity.json',dict(validation_only=True,test_opened=False,training_updates=0,new_inference=0,source_hashes_unchanged=True,original_profiles_reproduced=3,query_turns=7205,source_groups_folds=15,seconds=time.monotonic()-started))
 lines=['# Targeted open-set rejection — validation only','','No training/inference. Three systems with unchanged rankings/fusions; only confidence for accepting each proposed identity changes.1,441 chimeras × five rounds =7,205 correlated cases.','', '## Regole confrontate','','- **Score only:** original rejection using regional MCC support.','- **Score × margin:** multiply support by relative margin over the strongest competitor in the same region. Negative margins are clipped to zero.','- **Score with margin filter:** also requires relative margin at least0.05.','', 'Every other gallery identity competes, including the other proposed donor. Margin uses the region maximizing candidate support, not label-guided search. Confidence remains per identity: zero, one or two identities can be accepted.','', '## Source-group-excluded calibration comparison','','For each of15 unordered donor-group combinations, calibrate without queries containing those groups and apply to excluded cases. All five rounds of a chimera stay together. Shared gallery; rankings/fusions were previously chosen on the same validation, so this is not a fully independent pipeline evaluation. Development comparison only; test not accessed.','', 'Threshold calibrated at3% on calibration cases with neither donor known. The cap is not guaranteed on excluded cases. JSON also reports1% and5% caps.','', '| System | Rejection | Unknowns accepted ↓ | One donor: exact response ↑ | Both donors: exact pair ↑ |','|---|---|---:|---:|---:|']
 labels=dict(score_only='Score only',gap_soft='Punteggio × distacco',gap_gate_005='Filtro distacco ≥0,05')
 for name,r in results.items():
  for e in r['candidates']:
   a=e['profiles']['0.03']['oof_rates'];lines.append(f'| {name} | {labels[e["rule"]]} | {100*a["fpir"]:.2f}% | {100*a["one"]:.2f}% | {100*a["two"]:.2f}% |')
 lines+=['','## Declared selection','','A rule is eligible only with out-of-calibration FPIR≤3% and exact pairs≥60%; maximize exact one/two-known responses among eligible rules. If none meet both targets, no winner is proposed. Desired objectives, not guaranteed outcomes.']
 for name,r in results.items():lines.append(f'- **{name}:** '+(labels[r['selected_rule']] if r['selected_rule'] else 'no rule meets both targets.'))
 lines+=['','## Limiti e prossima decisione','','Stricter thresholds can reduce false acceptance while rejecting genuine donors. Compare confidence rules at the same cap separately from changing5% to3%. JSON includes optimistic full-validation calibration and source-group-excluded results; the former do not establish generalization.227 neither-known query/round cases are correlated: one acceptance is about0.44 percentage points. No iid p-value/interval claim. Results do not guarantee resolution of test shift. Freeze a choice before any test evaluation; none is run here.','','Files: `risultati.json` (all thresholds/folds/counts), `protocollo.json`, `cache_diagnostica.npz`, `hash_input.json`, `integrita.json`.']
 (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
 print('\n'.join(lines[-14:]),flush=True)
if __name__=='__main__':main()
