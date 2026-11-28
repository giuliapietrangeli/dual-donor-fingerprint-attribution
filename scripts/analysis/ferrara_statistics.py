"""Cache-only retrospective statistical audit of corrected-Ferrara test results.

Never loads images/model weights or changes checkpoints, rankings, thresholds, or selections.
Uses NumPy/SciPy already installed. Model scores are reconstructed and checked against
frozen result counts. Wilson/McNemar independence assumptions are explicitly separated
from dyadic sensitivity analysis conditional on the existing gallery and fitted models.
"""
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
import csv
import hashlib
import json
import os
import sys

import numpy as np
from scipy.stats import binomtest, norm, t as student_t

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/ferrara_statistics_v1'
PRIMARY = 'MCC regionale + DualeOverlap'
COMPARATORS = ('MCC regionale', 'MCC regionale + DMDpp')
CONFIG = dict(seed=20261119, bootstrap_replicates=20000, bootstrap_batch=1000,
              confidence=.95, comparisons=[[PRIMARY,b] for b in COMPARATORS],
              primary_metric='closed-set exact unordered pair rank1',
              multiplicity='Holm for the two planned comparisons, separately for each test family',
              paired_bootstrap='one common Multinomial(20,1/20) multiplicity for both donor roles; query weight m[A]*m[B]; all scans/directions retained together; fixed gallery',
              sandwich='intercept-only dyadic meat=sum(node residual sums squared)-sum(unordered dyad residual sums squared); finite factor (G-1)/(G-2); heuristic t(G-1)',
              interpretation='retrospective conditional audit; approximate sensitivity, not equivalence testing or independent confirmation',
              wilson='nominal iid-binomial intervals only; not dependence-robust; never used for EER')
SOURCES = ['ferrara_network_closed_set_v1/results.json',
           'ferrara_network_closed_set_v1/validation_choices.json',
           'pretrained_test_v1/results.json','pretrained_test_v1/protocol.json',
           'open_set_ferrara_test_v1/results.json','open_set_pretrained_test_v1/results.json',
           'ferrara_network_verification_v1/results.json','pretrained_verification_v1/results.json']


def read(path): return json.loads(path.read_text())
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)
def frozen(path,value):
    if path.exists() and read(path)!=value: raise ValueError(f'Frozen protocol changed: {path}')
    write(path,value)
def merge(a,b):
    for k,v in b.items():
        if k in a and a[k]!=v: raise ValueError(f'Duplicate baseline mismatch: {k}')
        a[k]=v
    return a


def wilson(k,n,confidence=.95):
    if not 0<=k<=n or n<=0: raise ValueError((k,n))
    z=norm.ppf((1+confidence)/2);p=k/n;den=1+z*z/n
    center=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return dict(successes=int(k),trials=int(n),estimate=float(p),wilson95=[float(max(0,center-half)),float(min(1,center+half))],assumption='iid Bernoulli; descriptive only for these dependent data')


def pair_score(matrix,left,right,harmonic):
    result=np.zeros(len(left)) if harmonic else np.full(len(left),-np.inf)
    for a,b in matrix.reshape(-1,2,20):
        for i,j in ((left,right),(right,left)):
            x,y=a[i],b[j]
            s=np.divide(2*x*y,x+y,out=np.zeros_like(x),where=x+y>0) if harmonic else x+y
            result=np.maximum(result,s)
    return result


def normalize(x,family):
    available=np.isfinite(x).all(1)
    clean=np.where(available[:,None],x,0.)
    if family=='Z-score': result=(clean-clean.mean(1,keepdims=True))/np.maximum(clean.std(1,keepdims=True),1e-8)
    elif family=='Min-max': result=(clean-clean.min(1,keepdims=True))/np.maximum(np.ptp(clean,axis=1,keepdims=True),1e-8)
    else: raise ValueError(family)
    return result,available


def fuse(g,n,config):
    family=config['family']
    if family=='Selettiva':
        top=np.sort(g,axis=1)[:,-2:]
        margin=(top[:,1]-top[:,0])/np.maximum(np.abs(top[:,1]),1e-8)
        a,_=normalize(g,'Z-score');b,available=normalize(n,'Z-score')
        gate=(margin<=config['margin'])&available;w=config['neural_weight']
        return np.where(gate[:,None],(1-w)*a+w*b,g),np.where(gate[:,None],np.isfinite(n),g>0)
    a,_=normalize(g,family);b,_=normalize(n,family);w=config['geometry_weight']
    return w*a+(1-w)*b,((g>0)&(w>0))|(np.isfinite(n)&(w<1))


def ranks(scores,valid,targets,tolerance):
    actual=scores[np.arange(len(targets)),targets]
    result=((scores>=actual[:,None]-tolerance)&valid).sum(1).astype(float)
    result[~valid[np.arange(len(targets)),targets]]=np.inf
    return result


def replay_closed(rows,ids,choices,external_choices,expected):
    left,right=np.triu_indices(20,1)
    lookup={(ids[i],ids[j]):k for k,(i,j) in enumerate(zip(left,right))}
    names=('NBIS globale','NBIS regionale','MCC globale','MCC regionale','DualeOverlap','Frammenti','DMDpp','AFRNet')
    matrices={n:[] for n in names};targets=[];hashes={}
    for index,row in enumerate(rows,1):
        q=row['query_id']
        path=ROOT/'outputs/ferrara_transfer_v2/native'/f'{q}.npz'
        hashes[str(path.relative_to(ROOT))]=sha(path)
        with np.load(path) as z:n,m=z['nbis'],z['mcc']
        for label,raw in (('NBIS',n),('MCC',m)):
            g=raw[0]
            matrices[label+' globale'].append(np.where(np.minimum(g[left],g[right])>0,g[left]+g[right],0))
            matrices[label+' regionale'].append(pair_score(raw[1:],left,right,True))
        path=ROOT/'outputs/ferrara_network_closed_set_v1/test_inference/scores'/f'{q}.npz'
        hashes[str(path.relative_to(ROOT))]=sha(path)
        with np.load(path) as z:
            for name,key in (('DualeOverlap','dual'),('Frammenti','fragments')):
                matrices[name].append(pair_score(z[key],left,right,False))
        for name in ('DMDpp','AFRNet'):
            path=ROOT/'outputs/pretrained_test_v1'/name/'scores'/f'{q}.npz'
            hashes[str(path.relative_to(ROOT))]=sha(path)
            with np.load(path) as z:matrices[name].append(pair_score(z['scores'][1:],left,right,False))
        pair=tuple(sorted((int(row['finger_a']),int(row['finger_b']))))
        targets.append(lookup[pair])
        if index%300==0: print(f'Rilettura score: {index}/{len(rows)}',flush=True)
    targets=np.asarray(targets);matrices={n:np.asarray(v) for n,v in matrices.items()}
    results={}
    for name,s in matrices.items():
        positive=name.startswith(('NBIS','MCC'))
        results[name]=ranks(s,s>0 if positive else np.isfinite(s),targets,1e-12 if name.startswith('NBIS') else 1e-7)
    for name,entry in choices.items():
        g,n=entry['geometry'],entry['neural'];config=entry['families'][entry['selected_family']]['config']
        scores,valid=fuse(matrices[g],matrices[n],config)
        results[name]=ranks(scores,valid,targets,1e-7)
    for name,entry in external_choices.items():
        scores,valid=fuse(matrices[entry['geometry']],matrices[entry['neural']],entry['config'])
        results[name]=ranks(scores,valid,targets,1e-7)
    assert set(results)==set(expected)
    for name,r in results.items():
        for k in (1,3,5,10):
            assert int((r<=k).sum())==expected[name]['ranks'][str(k)],(name,k)
    return results,hashes


def dyad_structure(rows,ids):
    pairs=sorted({tuple(sorted((int(r['finger_a']),int(r['finger_b'])))) for r in rows})
    lookup={p:k for k,p in enumerate(pairs)}
    index=np.array([lookup[tuple(sorted((int(r['finger_a']),int(r['finger_b']))))] for r in rows])
    nodes=np.array([[ids.index(a),ids.index(b)] for a,b in pairs])
    incidence=np.zeros((len(ids),len(pairs)))
    for edge,(a,b) in enumerate(nodes):incidence[a,edge]=incidence[b,edge]=1
    return pairs,index,nodes,incidence


def dyad_variance(y,index,incidence):
    residual=np.asarray(y,dtype=float)-np.mean(y)
    edge=np.bincount(index,weights=residual,minlength=incidence.shape[1])
    node=incidence@edge
    meat=float(node@node-edge@edge)
    g=incidence.shape[0];factor=(g-1)/(g-2)
    return dict(meat=meat,finite_factor=factor,variance=factor*meat/len(y)**2,
                assumption='disjoint source dyads independent conditional on fixed gallery; approximate with only20 nodes')


def holm(ps):
    ps=np.asarray(ps,dtype=float);order=np.argsort(ps);out=np.empty(len(ps));running=0.
    for rank,i in enumerate(order):
        running=max(running,(len(ps)-rank)*ps[i]);out[i]=min(1.,running)
    return out.tolist()


def bootstrap(correct,index,nodes,seed,replicates,batch):
    rng=np.random.default_rng(seed);e=len(nodes);n=len(index);g=20
    counts=np.bincount(index,minlength=e).astype(float)
    success=np.stack([np.bincount(index,weights=correct[:,j],minlength=e) for j in range(correct.shape[1])],1)
    out=[]
    for start in range(0,replicates,batch):
        mult=rng.multinomial(g,np.full(g,1/g),size=min(batch,replicates-start))
        weights=mult[:,nodes[:,0]]*mult[:,nodes[:,1]]
        den=weights@counts
        assert (den>0).all()
        out.append((weights@success)/den[:,None])
    return np.concatenate(out)


def tests_of_math():
    assert wilson(0,20)['wilson95'][0]==0 and wilson(20,20)['wilson95'][1]==1
    assert np.allclose(holm([.04,.01]),[.04,.02])
    rows=[dict(finger_a=a,finger_b=b) for a,b in [(1,2),(2,1),(1,3),(2,3),(3,4),(4,3)]]
    pairs,index,nodes,inc=dyad_structure(rows,[1,2,3,4])
    y=np.array([1,0,1,-1,0,1.]);res=y-y.mean()
    adjacency=np.array([[bool(set((r['finger_a'],r['finger_b']))&set((s['finger_a'],s['finger_b']))) for s in rows] for r in rows])
    direct=float(res@adjacency@res)
    assert np.isclose(dyad_variance(y,index,inc)['meat'],direct)
    # Role swaps and repeated acquisitions preserve one unordered cluster.
    assert index[0]==index[1] and index[-1]==index[-2]
    # Paired differences must be identical when systems are identical.
    assert binomtest(0,1,.5).pvalue==1


def aggregate_wilson(closed,opened,verification):
    results=[]
    def append(protocol,name,metric,k,n):results.append(dict(protocol=protocol,method=name,metric=metric,**wilson(k,n)))
    for name,e in closed.items():
        for k in (1,3,5):append('closed',name,'pair_rank'+str(k),e['ranks'][str(k)],e['total'])
    for name,e in opened.items():
        s=e['profiles']['0.05']['test']
        append('open',name,'FPIR_zero',s['0']['any_wrong_id'],s['0']['queries'])
        for k in ('1','2'):append('open',name,'exact_'+k,s[k]['exact'],s[k]['queries'])
    for name,e in verification.items():
        s=e['finger']['0.01']['test']
        append('finger',name,'TAR',s['donor_claims_accepted'],s['donor_claims'])
        append('finger',name,'both',s['both'],s['chimeras'])
        append('finger',name,'FMR',s['outsider_claims_accepted'],s['outsider_claims'])
        s=e['pair']['test']['tutte']
        append('pair',name,'FMR',s['false_matches'],s['impostor'])
        append('pair',name,'FNMR',s['false_nonmatches'],s['genuine'])
    return results


def pct(x):return f'{100*x:.2f}%'.replace('.',',')
def ci(x):return '['+'; '.join(pct(v) for v in x)+']'
def lab(s):return s.replace('Frammenti','ResNet per frammenti').replace('DMDpp','DMD++').replace('AFRNet','AFR-Net (riproduzione)')
def pval(x):return f'{x:.3g}'
def table(h,rows):return '\n'.join(['| '+' | '.join(h)+' |','|'+'---|'*len(h)]+['| '+' | '.join(map(str,r))+' |' for r in rows])


def main():
    tests_of_math();OUT.mkdir(exist_ok=True)
    metadata={str((ROOT/'outputs'/p).relative_to(ROOT)):sha(ROOT/'outputs'/p) for p in SOURCES}
    manifest=ROOT/'outputs/generation/ferrara_test_fvc2002_v2/manifest.json'
    metadata[str(manifest.relative_to(ROOT))]=sha(manifest)
    protocol=dict(config=CONFIG,inputs=metadata,script_sha256=sha(Path(__file__)),
                  scope='only corrected Ferrara test with validation-selected frozen configurations; no training/new inference',
                  prospective_status='plan frozen before new per-query analysis; retrospective because test aggregate results already observed')
    frozen(OUT/'protocol.json',protocol)
    c=read(ROOT/'outputs'/SOURCES[0]);choices=read(ROOT/'outputs'/SOURCES[1])
    ext=read(ROOT/'outputs/pretrained_test_v1/protocol.json')['candidates']
    closed=dict(c['test_baselines'])
    closed.update({n:e[choices[n]['selected_family']] for n,e in c['test_fusions'].items()})
    merge(closed,read(ROOT/'outputs/pretrained_test_v1/results.json'))
    opened=merge(read(ROOT/'outputs/open_set_ferrara_test_v1/results.json'),read(ROOT/'outputs/open_set_pretrained_test_v1/results.json'))
    verification=merge(read(ROOT/'outputs/ferrara_network_verification_v1/results.json'),read(ROOT/'outputs/pretrained_verification_v1/results.json'))
    rows=[r for r in read(manifest) if r['status']=='generated'];assert len(rows)==1489
    ids=read(ROOT/'data/protocol_a_v1/fingers.json')['groups']['test'];assert len(ids)==20
    replay,hashes=replay_closed(rows,ids,choices,ext,closed)
    frozen(OUT/'hash_score_input.json',hashes)
    names=list(replay);correct=np.column_stack([replay[n]<=1 for n in names]);pairs,index,nodes,incidence=dyad_structure(rows,ids)
    assert len(pairs)==190
    print('Rank1/3/5/10 reproduced for all19 methods. Resampling fingers...',flush=True)
    samples=bootstrap(correct,index,nodes,CONFIG['seed'],CONFIG['bootstrap_replicates'],CONFIG['bootstrap_batch'])
    intervals={};comparisons=[]
    for j,name in enumerate(names):
        x=correct[:,j].astype(float);v=dyad_variance(x,index,incidence)
        intervals[name]=dict(**wilson(int(x.sum()),len(x)),bootstrap_finger95=np.quantile(samples[:,j],[.025,.975]).tolist(),dyadic_variance=v)
    for other in COMPARATORS:
        a,b=names.index(PRIMARY),names.index(other);x,y=correct[:,a],correct[:,b]
        wins=int((x&~y).sum());losses=int((~x&y).sum());both=int((x&y).sum());neither=int((~x&~y).sum())
        p=binomtest(wins,wins+losses,.5,alternative='two-sided').pvalue if wins+losses else 1.
        delta=x.astype(float)-y.astype(float);variance=dyad_variance(delta,index,incidence)
        var=variance['variance'];se=np.sqrt(var) if var>0 else None
        robust_p=float(2*student_t.sf(abs(delta.mean()/se),len(ids)-1)) if se else None
        bs=samples[:,a]-samples[:,b]
        deletions=[]
        for finger in ids:
            keep=np.array([int(r['finger_a'])!=finger and int(r['finger_b'])!=finger for r in rows])
            deletions.append(dict(excluded_source_finger=finger,remaining_queries=int(keep.sum()),difference=float(delta[keep].mean())))
        comparisons.append(dict(primary=PRIMARY,comparator=other,total=len(rows),both_correct=both,
            primary_only_correct=wins,comparator_only_correct=losses,both_wrong=neither,
            difference=float(delta.mean()),mcnemar_exact_iid_p=float(p),dyadic_t_approx_p=robust_p,
            dyadic_se=float(se) if se else None,dyadic_variance=variance,
            bootstrap_difference95=np.quantile(bs,[.025,.975]).tolist(),
            bootstrap_difference975_bonferroni=np.quantile(bs,[.0125,.9875]).tolist(),
            leave_one_source_finger_out=deletions))
    for family in ('mcnemar_exact_iid_p','dyadic_t_approx_p'):
        values=[c[family] for c in comparisons]
        if all(p is not None for p in values):
            for c,p in zip(comparisons,holm(values)):c[family+'_holm']=p
    nominal=aggregate_wilson(closed,opened,verification)
    result=dict(config=CONFIG,identities=ids,generated_chimeras=len(rows),unordered_source_pairs=len(pairs),
                closed_intervals=intervals,paired_comparisons=comparisons,wilson_nominal_all=nominal,
                limitation='conditional on observed20 source fingers, fixed gallery, fixed successful generation and fitted networks; not training-seed uncertainty, not new-gallery transfer or universal confidence')
    write(OUT/'results.json',result)
    with (OUT/'decisioni_appaiate.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['query_id','finger_a','finger_b','scan','unordered_donor_pair']+names)
        for k,row in enumerate(rows):writer.writerow([row['query_id'],row['finger_a'],row['finger_b'],row['scan'],'+'.join(map(str,pairs[index[k]]))]+correct[k].astype(int).tolist())
    with (OUT/'descriptive_wilson_intervals.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['protocol','method','metric','successes','trials','estimate','wilson95_low','wilson95_high','assumption'])
        for e in nominal:writer.writerow([e[k] for k in ['protocol','method','metric','successes','trials','estimate']]+e['wilson95']+[e['assumption']])
    draw(result)
    report(result)
    # Immutability check after analysis: original scores/results are never rewritten.
    assert all(sha(ROOT/p)==h for p,h in metadata.items())
    assert all(sha(ROOT/p)==h for p,h in hashes.items())
    write(OUT/'integrity.json',dict(replayed_methods=19,replayed_ranks=[1,3,5,10],
        score_files=len(hashes),source_hashes_unchanged=True,mathematical_checks=True,
        actual_training_updates=0,new_matcher_calls=0,new_image_inference=0))
    print(json.dumps(comparisons,ensure_ascii=False,indent=2),flush=True)
    print('STATISTICAL ANALYSIS COMPLETED:',OUT/'REPORT.md',flush=True)


def draw(result):
    os.environ.setdefault('MPLCONFIGDIR','/tmp/fvc_statistica_matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    names=[PRIMARY,'MCC regionale + DMDpp','MCC regionale']
    for i,name in enumerate(names):
        d=result['closed_intervals'][name];center=100*d['estimate']
        for offset,key,color,legend in [(-.1,'wilson95','#888888','Wilson nominale (indipendenza)'),(.1,'bootstrap_finger95','#136f96','Finger resampling (sensitivity)')]:
            lo,hi=100*np.array(d[key]);axes[0].plot([lo,hi],[i+offset]*2,color=color,label=legend if i==0 else None);axes[0].scatter(center,i+offset,color=color,s=22)
    axes[0].set(yticks=range(3),yticklabels=['MCC reg. + DualeOverlap','MCC reg. + DMD++','MCC regionale'],xlabel='Exact-pair Rank-1 (%)',title='95% intervals: different assumptions');axes[0].legend(fontsize=8,loc='lower right')
    for i,c in enumerate(result['paired_comparisons']):
        lo,hi=100*np.array(c['bootstrap_difference975_bonferroni']);center=100*c['difference']
        axes[1].plot([lo,hi],[i]*2,color='#136f96');axes[1].scatter(center,i,color='#136f96')
    axes[1].axvline(0,color='gray',linestyle='--')
    axes[1].set(yticks=[0,1],yticklabels=['versus regional MCC','versus regional MCC + DMD++'],xlabel='DualeOverlap fusion gain (percentage points)',title='Paired difference:97.5% bootstrap per comparison')
    for a in axes:a.grid(axis='x',alpha=.2)
    fig.tight_layout();fig.savefig(OUT/'intervals.png',dpi=160);plt.close(fig)


def report(r):
    lines=['# Statistical analysis — corrected Ferrara generator','',
      'Retrospective analysis of the observed test. No new training, inference, thresholds or weights. All19 closed-set methods and Rank1/3/5/10 are reconstructed from saved scores and must match reported counts exactly.','',
      '## Prespecified question and comparisons','',
      'Compare **regional MCC + DualeOverlap**, not standalone DualeOverlap, with (1) regional MCC and (2) regional MCC + DMD++. Primary metric: exact unordered pair at Rank1,1,489 generated chimeras,20 fingers,190 unordered source pairs. Two comparisons, Holm-adjusted p-values within each test family.','',
      '## Why ordinary statistics are insufficient','',
      'Chimeras reuse fingers/acquisitions: A+B and A+C share A; A+B, B+A and their scans share a source pair. Ordinary McNemar assumes paired observations are independent across cases. Wilson assumes independent binomial trials. Omitting these qualifications would overstate certainty.','',
      'The gallery is common to all cases; references, weights and thresholds are treated as fixed. This analysis does not measure variation from new training, galleries or databases.','',
      '## Closed-set accuracy intervals','',
      'Wilson95% is a **nominal iid descriptive reference**. Bootstrap resamples20 fingers with replacement (20,000 replicates, seed20261119): query A+B receives weight m[A]×m[B], with the same multiplicity in both roles. Scans/directions stay together. Unobserved A=A diagonals are not invented; rates use weighted successful attempts. Chimeras and galleries are not regenerated.','',
      'With only20 nodes, this is assumption-dependent sensitivity analysis, not an exact interval or coverage guarantee. Resampling does not correct repeated test selection, generation missingness or domain shift.','',
      table(['Metodo','Rank1','Wilson95% nominale','Bootstrap dita95% (approssimato)'],[[lab(n),pct(e['estimate']),ci(e['wilson95']),ci(e['bootstrap_finger95'])] for n,e in r['closed_intervals'].items()]),'',
      '## Confronti appaiati','',
      'Our fusion wins means only regional MCC + DualeOverlap is correct; loses means only the comparator is correct. Recovered minus lost reconstructs the accuracy difference.','',
      table(['Controparte','Both correct','Our fusion wins','Our fusion loses','Entrambi sbagliano','Differenza (punti %)'],[[lab(c['comparator']),c['both_correct'],c['primary_only_correct'],c['comparator_only_correct'],c['both_wrong'],f"{100*c['difference']:+.2f}"] for c in r['paired_comparisons']]),'',
      '### Exact McNemar: reference under independence assumptions','',
      'Two-sided exact binomial test on discordant cases, null probability0.5. Exact refers to computation under assumptions, not validity with dependent observations. It is not used alone to claim superiority.','',
      table(['Controparte','p McNemar iid','p Holm iid'],[[lab(c['comparator']),pval(c['mcnemar_exact_iid_p']),pval(c['mcnemar_exact_iid_p_holm'])] for c in r['paired_comparisons']]),'',
      '### Donor dependence: bootstrap sensitivity and dyad-robust variance','',
      'Paired bootstrap differences use **the same replicates for both systems**. Alongside pointwise95%,97.5% per-comparison intervals apply Bonferroni across two comparisons; simultaneous coverage is approximate and depends on bootstrap validity.','',
      table(['Controparte','Differenza','Bootstrap95%','97.5% bootstrap per comparison'],[[lab(c['comparator']),pct(c['difference']),ci(c['bootstrap_difference95']),ci(c['bootstrap_difference975_bonferroni'])] for c in r['paired_comparisons']]),'',
      'Second check: intercept-only regression of correct/incorrect differences, centered residuals, residual sums per source pair and finger. Sandwich component is Σ_finger S²−Σ_pair S², divided by N², with finite factor19/18. It accounts for donor sharing in either role, not only the first donor. Calculation is checked against explicit allowed covariance sums on synthetic data.','',
      'The p-value uses an **approximate t distribution with19 degrees of freedom**, a conservative heuristic rather than an exact guarantee for20 fingers. Disjoint pairs must be conditionally independent given the gallery. More general dependence is unresolved.','',
      table(['Controparte','Dyadic standard error (percentage points)','p t dyad approssimato','p Holm dyad approssimato'],[[lab(c['comparator']),f"{100*c['dyadic_se']:.3f}" if c['dyadic_se'] else 'Not estimable',pval(c['dyadic_t_approx_p']) if c['dyadic_t_approx_p'] is not None else 'Not estimable',pval(c.get('dyadic_t_approx_p_holm',float('nan')))] for c in r['paired_comparisons']]),'',
      '### Leave-one-source-finger-out diagnostics','',
      'Exclude all queries containing each finger, keeping original scores/gallery:20 diagnostic subsets, **not20 new tests with smaller galleries**. This does not select favorable fingers to retain.','',
      table(['Controparte','Vantaggio minimo','Vantaggio massimo','Exclusions with positive gain'],[[lab(c['comparator']),pct(min(e['difference'] for e in c['leave_one_source_finger_out'])),pct(max(e['difference'] for e in c['leave_one_source_finger_out'])),str(sum(e['difference']>0 for e in c['leave_one_source_finger_out']))+'/20'] for c in r['paired_comparisons']]),'',
      '## Interpretation','']
    for c in r['paired_comparisons']:
        low,high=c['bootstrap_difference975_bonferroni']
        robust=c.get('dyadic_t_approx_p_holm',1.)
        if low>0 and robust is not None and robust<.05:
            verdict='The gain remains positive in both donor-dependence-aware checks under their stated assumptions. Favorable internal evidence, not universal proof or a new independent confirmation.'
        else:
            verdict='A positive point estimate is observed, but dependence-aware checks do not provide sufficiently consistent evidence of superiority at the selected level. This does not demonstrate equivalence or parity.'
        lines += ['- **Contro '+lab(c['comparator'])+':** '+verdict]
    lines += ['', '**Non-significance is not equivalence.** No equivalence/non-inferiority margin was specified before results. Failure to reject H0 is not demonstrated statistical parity.','',
       '## Wilson sulle altre metriche: allegato descrittivo','',
       '`descriptive_wilson_intervals.csv` contains Wilson95% for closed-set Rank1/3/5; open-set FPIR/exact-one/exact-two at5% validation; chimera–finger TAR/both-accepted/FMR at1%; pair FMR/FNMR at the validation threshold. Overlapping rounds/claims are correlated, so Wilson is not the main inferential interval. EER is **not** a Wilson quantity: it depends on the full curve and needs a different uncertainty procedure.','',
       '## Fonti metodologiche','',
       '- Aronow, Samii and Assenova (2015), [Cluster–Robust Variance Estimation for Dyadic Data](https://doi.org/10.1093/pan/mpv018): dependence between observations sharing a member; extension to repeated observations.','- Cameron e Miller, [Dyadic robust inference, manoscritto](https://economics.ucr.edu/wp-content/uploads/2024/04/dyadic_june2023.pdf): correzione finita(G−1)/(G−2). Le approssimazioni con pochi nodi richiedono cautela.','- Owen (2007), [The pigeonhole bootstrap](https://artowen.su.domains/reports/pbs2.pdf): reference for crossed-structure resampling. Shared multiplicity in both donor roles is explicitly dyadic node resampling, not a claim of exact application of a bipartite theorem.','- ASA, [Statement on p-values](https://doi.org/10.1080/00031305.2016.1154108): non-significance does not establish equality.','',
       '## Riproduzione e file','',
       'From the repository root: `python scripts/analysis/statistica_ferrara.py`. Reads scores and writes this analysis folder only; no model loading or training.','',
       '- `protocollo.json`: parameters/comparisons and hashes frozen before new per-query analysis.','- `decisioni_appaiate.csv`: correct/incorrect indicators for every query and method.','- `risultati.json`: counts, p-values, intervals and complete diagnostics.','- `descriptive_wilson_intervals.csv`: nominal intervals only, for all listed binomial metrics.','- `hash_score_input.json` and `integrita.json`: score provenance and immutability checks.','',
       '![Intervalli e differenze appaiate](intervals.png)']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
