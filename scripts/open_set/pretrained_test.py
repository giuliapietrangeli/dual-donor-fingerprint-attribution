"""Five predeclared external-model open-set candidates; cache-only test."""
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
import random

import numpy as np

import ferrara_test as previous
import pretrained_validation as development

ROOT=previous.ROOT
OUT=ROOT/'outputs/open_set_pretrained_test_v1'
VAL=development.OUT
SCORES=ROOT/'outputs/pretrained_test_v1'
NAMES=("MCC globale","MCC regionale","DMDpp","AFRNet",
       "MCC regionale + DMDpp","MCC regionale + AFRNet","MCC globale + AFRNet")


def collect_test():
    records=previous.closed.rows("test")
    ids=previous.closed.read(previous.closed.BASE["test"]/"protocol.json")["fingers"]
    order=list(ids);random.Random(42).shuffle(order)
    groups=[sorted(order[k:k+4]) for k in range(0,20,4)]
    values={n:[] for n in ("MCC globale","MCC regionale","DMDpp","AFRNet")};support={n:[] for n in values}
    truths,turns,qids=[],[],[];hashes={};i,j=np.triu_indices(16,1)
    for number,row in enumerate(records,1):
        q=row["query_id"];native=ROOT/'outputs/ferrara_transfer_v2/native'/(q+".npz")
        with np.load(native) as z:m=z["mcc"]
        hashes[str(native.relative_to(ROOT))]=previous.closed.transfer.sha(native)
        neural={}
        for name in ("DMDpp","AFRNet"):
            path=SCORES/name/"scores"/(q+".npz")
            hashes[str(path.relative_to(ROOT))]=previous.closed.transfer.sha(path)
            with np.load(path) as z:neural[name]=z["scores"]
            assert neural[name].shape==m.shape
        for turn,excluded in enumerate(groups):
            keep=[k for k,f in enumerate(ids) if f not in excluded]
            local=[ids[k] for k in keep]
            target={int(row["finger_a"]),int(row["finger_b"])}
            truths.append([f in target for f in local]);turns.append(turn);qids.append(q)
            matrix=m[:,keep];g=matrix[0]
            values["MCC globale"].append(np.where(np.minimum(g[i],g[j])>0,g[i]+g[j],0));support["MCC globale"].append(g)
            values["MCC regionale"].append(development.engine.pair_scores(matrix[1:],i,j,True))
            support["MCC regionale"].append(matrix[1:].max(0,initial=0))
            for name,raw in neural.items():
                regions=raw[1:,keep].reshape(-1,2,16)
                values[name].append(development.engine.pair_scores(regions,i,j))
                support[name].append(regions.max(axis=(0,1),initial=-np.inf))
        if number%300==0:print(f"Cache test preaddestrati {number}/{len(records)}",flush=True)
    assert len(records)==1489
    return ({k:np.asarray(v,dtype=float) for k,v in values.items()},{k:np.asarray(v,dtype=float) for k,v in support.items()},
             np.asarray(truths,dtype=bool),np.asarray(turns),qids,groups,hashes)


def main():
    all_choices=previous.closed.read(VAL/'validation_choices.json')
    choices={n:all_choices[n] for n in NAMES}
    samples=previous.closed.read(VAL/"cdf_calibrazione.json")
    # Verify exact replay on validation before any test score is read.
    values,support,truth,donors,turns,qids,groups,hashes=development.collect()
    assert hashes==previous.closed.read(VAL/"hash_cache.json")
    cdfs=previous.cdf_transform(support,samples)
    for name,entry in choices.items():
        ls=None
        if entry["selected"]["config"]["family"]=="Logistica":
            g,n=name.rsplit(" + ",1)
            ls,_=development.engine.logistic_oof(previous.closed.ingredients(values[g],values[n]),truth,donors,groups)
        ix,en,c=previous.predict(name,entry,values,support,cdfs,ls)
        for cap,p in entry["selected"]["profiles"].items():
            assert development.engine.evaluate(truth,ix,en,c,p["threshold"])==p["metrics"],(name,cap)
    print('Validation reproduced exactly for five candidates and two references; thresholds unchanged.',flush=True)
    OUT.mkdir(exist_ok=True)
    primary=max(choices,key=lambda n:sum(choices[n]["selected"]["profiles"]["0.05"]["metrics"][k]["exact"] for k in ("1","2")))
    paths=[Path(__file__),Path(previous.__file__),Path(development.__file__),Path(development.engine.__file__),
           VAL/'validation_choices.json',VAL/"cdf_calibrazione.json",VAL/'protocol.json',SCORES/'protocol.json']
    previous.closed.freeze(OUT/'protocol.json',dict(methods=list(NAMES),primary=primary,
        selection="five candidates authorized before test; two geometric references; no fitting or threshold tuning on test",
        frozen_choices=choices,scope="supplementary previously observed test",
        hashes={str(p.relative_to(ROOT)):previous.closed.transfer.sha(p) for p in paths}))
    values,support,truth,turns,qids,groups,hashes=collect_test()
    assert len(truth)==7445 and len(set(qids))==1489
    previous.closed.freeze(OUT/"hash_test.json",hashes);previous.closed.freeze(OUT/'test_groups.json',groups)
    cdfs=previous.cdf_transform(support,samples);results={}
    for name,entry in choices.items():
        ix,en,c=previous.predict(name,entry,values,support,cdfs)
        profiles={}
        for cap,p in entry["selected"]["profiles"].items():
            t=p["threshold"]
            profiles[cap]=dict(threshold=t,validation=p["metrics"],
                test=development.engine.evaluate(truth,ix,en,c,t),
                test_by_turn={str(k):development.engine.evaluate(truth[turns==k],ix[turns==k],en[turns==k],c[turns==k],t) for k in range(5)})
        results[name]=dict(config=entry["selected"]["config"],profiles=profiles)
    previous.closed.transfer.write(OUT/'results.json',results)
    lines=['# Pretrained open set — corrected Ferrara test', "",
        'Five agreed candidates and two MCC references. Validation metrics reproduced exactly and fusion scores/thresholds frozen before test. No training, inference, matching or recalibration.', "",
        f"Primary method selected on validation: {primary}.1,489 test chimeras from1,520 attempts,31 failures separate; five16-finger rounds with four excluded,7,445 correlated trials sharing fingers/chimeras. Previously observed test: supplementary evaluation, not new independent confirmation.", "",
        'Lower FPIR is better: any identity accepted with no donor enrolled. Higher exact-one means only the known donor returned. Higher exact-two means exactly both returned. The nominal validation cap is not a test guarantee.']
    for cap in ("0.05","0.01","0.1"):
        lines += ["",f"## Tetto FPIR validation {100*float(cap):g}%", "",
                  '| Method | Validation FPIR ↓ | Test FPIR ↓ | Validation exact-one ↑ | Test exact-one ↑ | Validation exact-two ↑ | Test exact-two ↑ |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for name,entry in results.items():
            p=entry["profiles"][cap];cells=[]
            for count,field in (("0","any_wrong_id"),("1","exact"),("2","exact")):
                for split in ("validation","test"):
                    s=p[split][count];cells.append(f'{s[field]}/{s["queries"]} ({100*s[field]/s["queries"]:.2f}%)')
            lines.append('| '+name+" | "+" | ".join(cells)+" |")
    lines += ["", 'The1/5/10% profiles only vary preselected thresholds, not model choice. DMD++/AFR-Net are declared closed-set adaptations, not equivalent to original paper results. JIPNet excluded for cost. Do not select new weights/thresholds from this table.']
    (OUT/"REPORT.md").write_text("\n".join(lines)+"\n")
    print(f"PRETRAINED OPEN SET COMPLETED: {OUT/'REPORT.md'}",flush=True)


if __name__=="__main__":main()
