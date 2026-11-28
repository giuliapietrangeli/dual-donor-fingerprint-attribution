"""Apply frozen validation-selected open-set rules to cached Ferrara test scores."""
import argparse
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
import random

import numpy as np

import ferrara_validation as validation

ROOT=validation.ROOT
closed=validation.closed
OUT=ROOT/"outputs/open_set_ferrara_test_v1"
VAL=validation.OUT


def collect_test(limit=None):
    records=closed.rows("test")
    if limit:records=records[:limit]
    ids=closed.read(closed.BASE["test"]/"protocol.json")["fingers"]
    shuffled=list(ids);random.Random(42).shuffle(shuffled)
    groups=[sorted(shuffled[i:i+4]) for i in range(0,20,4)]
    values={n:[] for n in closed.GEOMETRY+closed.NEURAL};support={n:[] for n in values}
    truths,turns,qids=[],[],[];hashes={}
    i,j=np.triu_indices(16,1)
    for number,row in enumerate(records,1):
        q=row["query_id"]
        geometry=ROOT/'outputs/ferrara_transfer_v2/native'/(q+".npz")
        neural=closed.OUT/"test_inference/scores"/(q+".npz")
        for path in (geometry,neural):hashes[str(path.relative_to(ROOT))]=closed.transfer.sha(path)
        with np.load(geometry) as z:n,m=z["nbis"],z["mcc"]
        with np.load(neural) as z:d,f=z["dual"],z["fragments"]
        assert n.shape==m.shape and n.shape[0]==1+2*len(f)
        for turn,excluded in enumerate(groups):
            keep=[k for k,finger in enumerate(ids) if finger not in excluded]
            local=[ids[k] for k in keep]
            donors={int(row["finger_a"]),int(row["finger_b"])}
            truths.append([finger in donors for finger in local]);turns.append(turn);qids.append(q)
            for name,matrix in (("NBIS",n[:,keep]),("MCC",m[:,keep])):
                s=matrix[0]
                values[name+" globale"].append(np.where(np.minimum(s[i],s[j])>0,s[i]+s[j],0))
                support[name+" globale"].append(s)
                values[name+" regionale"].append(validation.pair_scores(matrix[1:],i,j,True))
                support[name+" regionale"].append(matrix[1:].max(0,initial=0))
            for name,matrix in (("DualeOverlap",d[:,:,keep]),("Frammenti",f[:,:,keep])):
                values[name].append(validation.pair_scores(matrix,i,j))
                support[name].append(matrix.max(axis=(0,1),initial=-np.inf))
        if number%300==0:print(f"Cache test: {number}/{len(records)}",flush=True)
    return ({k:np.asarray(v) for k,v in values.items()},{k:np.asarray(v) for k,v in support.items()},
             np.asarray(truths,dtype=bool),np.asarray(turns),qids,groups,hashes)


def predict(name,entry,values,support,cdfs,logistic_scores=None):
    config=entry["selected"]["config"]
    if config["family"]=="singolo":
        positive=name in closed.GEOMETRY
        indices,enabled=validation.proposals(values[name],values[name]>0 if positive else np.isfinite(values[name]),
                                             1e-7,support[name] if positive else None)
        return indices,enabled,np.take_along_axis(support[name],indices,1)
    geometry,neural=name.rsplit(" + ",1)
    p=closed.ingredients(values[geometry],values[neural])
    if config["family"]=="Logistica":
        if logistic_scores is None:
            model=entry["logistic_model"]
            scores=closed.log_features(p)@np.asarray(model["coefficients"])+model["intercept"]
        else:scores=logistic_scores
        valid=(p["g"]>0)|np.isfinite(p["n"]);tol=1e-7
    else:scores,valid,tol=validation.family_scores(p,config)
    indices,enabled=validation.proposals(scores,valid,tol,support[geometry] if config.get("geometry_weight")==1 else None)
    if config["rejection"]=="raw_geometry":confidence=np.take_along_axis(support[geometry],indices,1)
    else:
        w=config["rejection_geometry_weight"]
        confidence=w*np.take_along_axis(cdfs[geometry],indices,1)+(1-w)*np.take_along_axis(cdfs[neural],indices,1)
    return indices,enabled,confidence


def cdf_transform(support,samples):
    result={}
    for name,raw in support.items():
        x=np.asarray(samples[name])
        result[name]=np.searchsorted(x,raw,side="right")/len(x) if len(x) else np.zeros_like(raw)
    return result


def replay_validation(choices,samples):
    values,support,truth,donors,turns,qids,groups,hashes=validation.collect()
    cdfs=cdf_transform(support,samples)
    for name,entry in choices.items():
        ls=None
        if entry["selected"]["config"]["family"]=="Logistica":
            g,n=name.rsplit(" + ",1)
            ls,_=validation.logistic_oof(closed.ingredients(values[g],values[n]),truth,donors,groups)
        indices,enabled,confidence=predict(name,entry,values,support,cdfs,ls)
        for cap,profile in entry["selected"]["profiles"].items():
            result=validation.evaluate(truth,indices,enabled,confidence,profile["threshold"])
            assert result==profile["metrics"],(name,cap,'validation not reproduced')
    assert hashes==closed.read(VAL/"hash_cache.json"),"Cache validation cambiate"
    print('Validation reproduced exactly:14 methods, all profiles. No recalibration.',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--run",action="store_true");args=parser.parse_args()
    choices=closed.read(VAL/'validation_choices.json');samples=closed.read(VAL/"cdf_calibrazione.json")
    assert len(choices)==14
    replay_validation(choices,samples)
    if not args.run:return
    OUT.mkdir(exist_ok=True)
    # Declare primary before loading test scores; all other methods remain fixed comparators.
    primary=max(choices,key=lambda name:sum(choices[name]["selected"]["profiles"]["0.05"]["metrics"][k]["exact"] for k in ("1","2")))
    paths=[Path(__file__),Path(validation.__file__),Path(closed.__file__),VAL/'validation_choices.json',
           VAL/"cdf_calibrazione.json",VAL/'protocol.json',closed.OUT/'protocol.json',
           closed.OUT/'results.json',closed.GEN["test"]/"manifest.json"]
    closed.freeze(OUT/'protocol.json',dict(primary=primary,methods=list(choices),main_cap_validation=.05,
        caps=list(validation.CAPS),selection="all configurations/thresholds from validation; no test selection",
        groups="seed42 shuffle test20 fingers; five disjoint excluded groups of4",
        scope="supplementary already observed test; no new training or fusion fitting",
        hashes={str(p.relative_to(ROOT)):closed.transfer.sha(p) for p in paths}))
    values,support,truth,turns,qids,groups,hashes=collect_test()
    assert len(truth)==1489*5 and len(set(qids))==1489
    closed.freeze(OUT/"hash_cache_test.json",hashes)
    closed.freeze(OUT/'test_groups.json',groups)
    cdfs=cdf_transform(support,samples)
    results={}
    for name,entry in choices.items():
        indices,enabled,confidence=predict(name,entry,values,support,cdfs)
        profiles={}
        for cap,profile in entry["selected"]["profiles"].items():
            threshold=profile["threshold"]
            profiles[cap]=dict(threshold=threshold,validation=profile["metrics"],
                test=validation.evaluate(truth,indices,enabled,confidence,threshold),
                test_by_turn={str(k):validation.evaluate(truth[turns==k],indices[turns==k],enabled[turns==k],confidence[turns==k],threshold) for k in range(5)})
        results[name]=dict(config=entry["selected"]["config"],profiles=profiles)
    closed.transfer.write(OUT/'results.json',results)
    lines=['# Corrected Ferrara open set — test', "",
           'Validation reproduced exactly before test: identical scores, rules and thresholds for all methods/profiles. No new training, fusion fitting or test calibration.', "",
           f"Primary method selected before reading test scores: **{primary}**. Test was observed in previous experiments: supplementary evaluation, not new independent confirmation.", "",
           '1,489 generated test chimeras from1,520 attempts;31 failures separate. Each chimera evaluated in5 rounds, gallery16 fingers, four withheld per round. These7,445 trials share images/fingers and are not independent samples.', "",
           'FPIR: any identity accepted with neither donor enrolled; lower is better. Exact-one: only the enrolled donor returned. Exact-two: exactly both donors returned; higher is better. Nominal caps concern validation and are NOT guaranteed on test.']
    for cap in ("0.05","0.01","0.1"):
        lines += ["",f"## Thresholds fixed at validation cap {100*float(cap):g}%", "",
                  '| Method | Validation FPIR ↓ | Test FPIR ↓ | Validation exact-one ↑ | Test exact-one ↑ | Validation exact-two ↑ | Test exact-two ↑ |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for name,entry in results.items():
            v,t=entry["profiles"][cap]["validation"],entry["profiles"][cap]["test"]
            cells=[]
            for count,field in (("0","any_wrong_id"),("1","exact"),("2","exact")):
                for data in (v,t):
                    s=data[count];cells.append(f'{s[field]}/{s["queries"]} ({100*s[field]/s["queries"]:.2f}%)')
            lines.append('| '+name+" | "+" | ".join(cells)+" |")
    lines += ["", 'Profiles1/5/10% vary only validation-fixed thresholds, not fusion. Do not select a new primary method from this table. Small count differences, especially neither-enrolled cases, require caution. No implication of generator realism or person independence.']
    (OUT/"REPORT.md").write_text("\n".join(lines)+"\n")
    print(f"OPEN-SET TEST COMPLETED: {OUT/'REPORT.md'}",flush=True)


if __name__=="__main__":main()
