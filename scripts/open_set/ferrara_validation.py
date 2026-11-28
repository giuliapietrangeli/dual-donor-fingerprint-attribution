"""Validation-only open-set development from cached corrected-Ferrara scores."""
import argparse
import json
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/evaluation'))
import ferrara_network_fusion as closed

OUT=ROOT/"outputs/open_set_ferrara_validation_v2"
CAPS=(.01,.05,.1)
MAIN_CAP=.05
REJECTION_WEIGHTS=(0.,.25,.5,.75,1.)


def read(path):return closed.read(path)


def pair_scores(matrix,i,j,harmonic=False):
    result=np.zeros(len(i)) if harmonic else np.full(len(i),-np.inf)
    for a,b in matrix.reshape(-1,2,16):
        for left,right in ((i,j),(j,i)):
            x,y=a[left],b[right]
            score=np.divide(2*x*y,x+y,out=np.zeros_like(x),where=x+y>0) if harmonic else x+y
            result=np.maximum(result,score)
    return result


def collect(limit=None):
    records=closed.rows("validation")
    if limit:records=records[:limit]
    ids=read(closed.BASE["validation"]/"protocol.json")["fingers"]
    groups=read(ROOT/'outputs/open_set_mix_validation_v1/protocol.json')["excluded_groups"]
    assert sorted(sum(groups,[]))==sorted(ids) and all(len(g)==4 for g in groups)
    selection=read(closed.NIGHT/"completed.json")
    values={n:[] for n in closed.GEOMETRY+closed.NEURAL}
    support={n:[] for n in values}
    truths,donors,turns,qids=[],[],[],[]
    hashes={}
    i,j=np.triu_indices(16,1)
    for number,row in enumerate(records,1):
        q=row["query_id"]
        native=closed.OUT/"geometry/validation/native"/(q+".npz")
        hashes[str(native.relative_to(ROOT))]=closed.transfer.sha(native)
        with np.load(native) as z:n,m=z["nbis"],z["mcc"]
        neural={}
        for label in closed.NEURAL:
            path=ROOT/selection[label]["best_validation_folder"]/"validation_scores"/(q+".npz")
            hashes[str(path.relative_to(ROOT))]=closed.transfer.sha(path)
            with np.load(path) as z:neural[label]=z["scores"]
        assert n.shape==m.shape and n.shape[0]==1+2*len(neural["Frammenti"])
        for turn,excluded in enumerate(groups):
            keep=[k for k,f in enumerate(ids) if f not in excluded];local=[ids[k] for k in keep]
            pair=tuple(sorted((int(row["finger_a"]),int(row["finger_b"]))))
            truth=np.array([f in pair for f in local])
            truths.append(truth);donors.append(pair);turns.append(turn);qids.append(q)
            for label,matrix in (("NBIS",n[:,keep]),("MCC",m[:,keep])):
                s=matrix[0]
                values[label+" globale"].append(np.where(np.minimum(s[i],s[j])>0,s[i]+s[j],0))
                support[label+" globale"].append(s)
                values[label+" regionale"].append(pair_scores(matrix[1:],i,j,True))
                support[label+" regionale"].append(matrix[1:].max(0,initial=0))
            for label in closed.NEURAL:
                a=neural[label][:,:,keep]
                values[label].append(pair_scores(a,i,j))
                support[label].append(a.max(axis=(0,1),initial=-np.inf))
        if number%300==0:print(f"Cache validation: {number}/{len(records)}",flush=True)
    return ({k:np.asarray(v) for k,v in values.items()},{k:np.asarray(v) for k,v in support.items()},
            np.asarray(truths),donors,np.asarray(turns),qids,groups,hashes)


def proposals(scores,valid,tolerance,single_support=None):
    i,j=np.triu_indices(16,1)
    masked=np.where(valid,scores,-np.inf)
    best=masked.argmax(1);peak=masked[np.arange(len(best)),best]
    unique=(np.isfinite(peak)&((masked>=peak[:,None]-tolerance).sum(1)==1))
    indices=np.column_stack([i[best],j[best]])
    enabled=np.broadcast_to(unique[:,None],indices.shape).copy()
    if single_support is not None:
        # Match the previous geometric singleton fallback only when no positive pair exists.
        a=single_support.argmax(1);top=single_support[np.arange(len(a)),a]
        fallback=(~valid.any(1))&(top>0)&((single_support>=top[:,None]-1e-7).sum(1)==1)
        indices[fallback,0]=a[fallback];enabled[fallback,0]=True;enabled[fallback,1]=False
    return indices,enabled


def evaluate(truth,indices,enabled,confidence,threshold):
    # NumPy's weak scalar promotion can round a float64 threshold back to float32.
    # Preserve the nextafter boundary used by calibration in both operations.
    confidence=np.asarray(confidence,dtype=np.float64)
    accept=enabled&(confidence>=threshold)
    correct=np.take_along_axis(truth,indices,axis=1)
    recovered=(accept&correct).sum(1)
    wrong=(accept&~correct).any(1)
    exact=(recovered==truth.sum(1))&~wrong
    rejected=~accept.any(1)
    result={}
    for count in range(3):
        mask=truth.sum(1)==count
        result[str(count)]=dict(queries=int(mask.sum()),exact=int((exact&mask).sum()),
            any_wrong_id=int((wrong&mask).sum()),known_donors_recovered=int(recovered[mask].sum()),
            all_rejected=int((rejected&mask).sum()))
    return result


def threshold(truth,enabled,confidence,cap):
    confidence=np.asarray(confidence,dtype=np.float64)
    unknown=truth.sum(1)==0
    peaks=np.max(np.where(enabled,confidence,-np.inf),axis=1)[unknown]
    assert len(peaks)>0
    budget=int(cap*len(peaks))
    return float(np.nextafter(np.sort(peaks)[-budget-1],np.inf))


def cdf(raw,unknown):
    samples=raw[unknown].ravel();samples=np.sort(samples[np.isfinite(samples)])
    if not len(samples):return np.zeros_like(raw),[]
    return np.searchsorted(samples,raw,side="right")/len(samples),samples.tolist()


def logistic_oof(p,truth,donors,groups):
    group={f:k for k,g in enumerate(groups) for f in g}
    keys=[tuple(sorted({group[a],group[b]})) for a,b in donors]
    i,j=np.triu_indices(16,1)
    target=truth[:,i]&truth[:,j]
    features=closed.log_features(p)
    both=truth.sum(1)==2
    scores=np.full(target.shape,np.nan);folds=[]
    for key in sorted(set(keys)):
        held=set(key)
        fit=np.array([not held.intersection(k) for k in keys])&both
        test=np.array([k==key for k in keys])
        assert fit.any() and test.any()
        model=LogisticRegression(C=1.,class_weight="balanced",max_iter=400,random_state=42)
        model.fit(features[fit].reshape(-1,4),target[fit].ravel())
        assert model.n_iter_.max()<400
        scores[test]=model.decision_function(features[test].reshape(-1,4)).reshape(-1,120)
        folds.append(dict(held_groups=list(key),fit=int(fit.sum()),evaluation=int(test.sum())))
    assert np.isfinite(scores).all()
    model=LogisticRegression(C=1.,class_weight="balanced",max_iter=400,random_state=42)
    model.fit(features[both].reshape(-1,4),target[both].ravel())
    assert model.n_iter_.max()<400
    return scores,dict(coefficients=model.coef_[0].tolist(),intercept=float(model.intercept_[0]),folds=folds,
                       fit_policy="only both-enrolled queries; OOF excludes source donor groups across all turns")


def family_scores(p,config):
    if config["family"]=="Borda":
        w=config["geometry_weight"]
        a=np.maximum(0,(121-p["rg"])/120);b=np.maximum(0,(121-p["rn"])/120)
        valid=((p["g"]>0)&(w>0))|(np.isfinite(p["n"])&(w<1))
        return w*a+(1-w)*b,valid,1e-12
    return closed.apply(p,config)


def profiles(truth,indices,enabled,confidence):
    result={}
    for cap in CAPS:
        t=threshold(truth,enabled,confidence,cap)
        m=evaluate(truth,indices,enabled,confidence,t)
        assert m["0"]["any_wrong_id"]<=int(cap*m["0"]["queries"])
        result[str(cap)]=dict(threshold=t,metrics=m)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--run",action="store_true");args=parser.parse_args()
    values,support,truth,donors,turns,qids,groups,hashes=collect(None if args.run else 30)
    if not args.run:
        for name in values:
            positive=name in closed.GEOMETRY
            ix,en=proposals(values[name],values[name]>0 if positive else np.isfinite(values[name]),1e-7,
                             support[name] if positive else None)
            confidence=np.take_along_axis(support[name],ix,1)
            m=evaluate(truth,ix,en,confidence,0.)
            assert sum(m[str(k)]["queries"] for k in range(3))==len(truth)
        print('Checks passed: five rounds, four excluded fingers,120 pairs; no test or new matching.',flush=True)
        return
    OUT.mkdir(exist_ok=True)
    deps=[Path(__file__),Path(closed.__file__),closed.NIGHT/"completed.json",closed.OUT/"validation_choices_seal.json",
          ROOT/'outputs/open_set_mix_validation_v1/protocol.json',closed.GEN["validation"]/"manifest.json"]
    closed.freeze(OUT/'protocol.json',dict(excluded_groups=groups,validation_only=True,gallery=16,turns=5,
        grid=closed.GRID,main_cap=MAIN_CAP,profile_caps=list(CAPS),rejection_weights=list(REJECTION_WEIGHTS),
        ranking_families=list(closed.FAMILIES),selection="maximize exact one+two enrolled; first grid entry on ties",
        rejection="raw geometry support or weighted empirical unknown-identity support CDFs; all calibrated on validation",
        logistic="OOF across source donor groups and all turns; fit only two-enrolled query pair labels",
        hashes={str(p.relative_to(ROOT)):closed.transfer.sha(p) for p in deps}))
    closed.freeze(OUT/"hash_cache.json",hashes)
    unknown=truth.sum(1)==0
    cdfs={};calibration={}
    for name,raw in support.items():cdfs[name],calibration[name]=cdf(raw,unknown)
    closed.transfer.write(OUT/"cdf_calibrazione.json",calibration)
    choices={}
    for name in values:
        positive=name in closed.GEOMETRY
        ix,en=proposals(values[name],values[name]>0 if positive else np.isfinite(values[name]),1e-7,support[name] if positive else None)
        confidence=np.take_along_axis(support[name],ix,1)
        choices[name]=dict(selected=dict(config=dict(family="singolo",rejection="raw"),profiles=profiles(truth,ix,en,confidence)))
    for geometry in closed.GEOMETRY:
        for neural in closed.NEURAL:
            name=geometry+" + "+neural
            print(f"Open set validation: {name}",flush=True)
            p=closed.ingredients(values[geometry],values[neural]);grid=[];family_best={}
            logistic,log_model=logistic_oof(p,truth,donors,groups)
            configs=[]
            for family in closed.FAMILIES:
                if family=="Logistica":configs.append(dict(family=family))
                elif family=="Selettiva":configs.extend(dict(family=family,margin=t,neural_weight=w) for t in closed.GRID["selective_margins"] for w in closed.GRID["selective_neural_weights"])
                else:configs.extend(dict(family=family,geometry_weight=w) for w in closed.GRID["geometry_weights"])
            for config in configs:
                if config["family"]=="Logistica":scores,valid,tol=logistic,(p["g"]>0)|np.isfinite(p["n"]),1e-7
                else:scores,valid,tol=family_scores(p,config)
                fallback=support[geometry] if config.get("geometry_weight")==1 else None
                ix,en=proposals(scores,valid,tol,fallback)
                raw=np.take_along_axis(support[geometry],ix,1)
                gc=np.take_along_axis(cdfs[geometry],ix,1);nc=np.take_along_axis(cdfs[neural],ix,1)
                rejection=[("raw_geometry",None,raw)]+[("cdf_mix",w,w*gc+(1-w)*nc) for w in REJECTION_WEIGHTS]
                for rejection_name,w,confidence in rejection:
                    t=threshold(truth,en,confidence,MAIN_CAP)
                    m=evaluate(truth,ix,en,confidence,t)
                    assert m["0"]["any_wrong_id"]<=int(MAIN_CAP*m["0"]["queries"])
                    entry=dict(config=dict(**config,rejection=rejection_name,rejection_geometry_weight=w),threshold=t,metrics=m)
                    grid.append(entry)
                    key=m["1"]["exact"]+m["2"]["exact"]
                    family=config["family"]
                    if family not in family_best or key>family_best[family]["metrics"]["1"]["exact"]+family_best[family]["metrics"]["2"]["exact"]:
                        entry["profiles"]=profiles(truth,ix,en,confidence)
                        entry["by_turn"]={str(turn):evaluate(truth[turns==turn],ix[turns==turn],en[turns==turn],confidence[turns==turn],t) for turn in range(5)}
                        family_best[family]=entry
            selected=max(family_best.values(),key=lambda e:e["metrics"]["1"]["exact"]+e["metrics"]["2"]["exact"])
            choices[name]=dict(selected=selected,families=family_best,grid=grid,logistic_model=log_model)
            closed.transfer.write(OUT/"partial_validation_choices.json",choices)
    closed.transfer.write(OUT/'validation_choices.json',choices)
    lines=['# Corrected Ferrara open set — validation only', "",
           f"1,441 chimeras, five rounds,16-finger gallery. Total {len(truth)} correlated query/round comparisons. No test or new neural training. Networks use DualeOverlap12,000 and Frammenti17,000 checkpoints.", "",
           'Exploratory validation selection maximizes exact responses with one/two known donors subject to FPIR≤5% when neither is enrolled. Calibration and selection share development data; these are not independent estimates. Freeze choices before test without test-driven adjustments.', "",
           'Neither enrolled: low false acceptance is better. One enrolled: return that finger only. Both enrolled: return exactly both. Separate support thresholds permit0/1/2 outputs. Rankings/normalization are recomputed for the reduced gallery, not simply filtered from closed-set rankings.', "",
           '| Method | Selected technique | Neither enrolled: FPIR ↓ | One enrolled: exact ↑ | Both enrolled: exact ↑ |', '|---|---|---:|---:|---:|']
    for name,x in choices.items():
        selected=x["selected"];profile=selected["profiles"]["0.05"];m=profile["metrics"]
        config=selected["config"]
        cells=[f'{m["0"]["any_wrong_id"]}/{m["0"]["queries"]} ({100*m["0"]["any_wrong_id"]/m["0"]["queries"]:.2f}%)']
        cells += [f'{m[k]["exact"]}/{m[k]["queries"]} ({100*m[k]["exact"]/m[k]["queries"]:.2f}%)' for k in ("1","2")]
        lines.append('| '+name+" | "+config["family"]+" | "+" | ".join(cells)+" |")
    lines += ["", 'JSON contains all configurations/thresholds and FPIR1/5/10% profiles for the selected configuration, plus per-round fusion results. Profiles vary only threshold, not fusion choice. Endpoint weights are included: zero neural weight does not demonstrate neural contribution.', "",
              'Logistic fusion uses out-of-fold predictions excluding both source-donor groups from fitting queries across all rounds of each chimera. Gallery is shared. Final coefficients fit all two-known-donor queries for later test application only, not to inflate validation results.']
    (OUT/"REPORT.md").write_text("\n".join(lines)+"\n")
    print(f"VALIDATION COMPLETED: {OUT/'REPORT.md'}. Test NOT executed.",flush=True)


if __name__=="__main__":main()
