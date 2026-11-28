"""All three claim scenarios for external descriptors, from frozen cached scores."""
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/evaluation'))
import ferrara_network_verification as previous

closed=previous.closed
VAL=ROOT/'outputs/pretrained_validation_v1'
TEST=ROOT/'outputs/pretrained_test_v1'
OUT=ROOT/'outputs/pretrained_verification_v1'
MODELS=("DMDpp","AFRNet")
MIXES=tuple(g+" + "+n for g in ("MCC globale","MCC regionale") for n in MODELS)


def collect(split,choices):
    records=closed.rows(split);ids=closed.read(closed.BASE[split]/"protocol.json")["fingers"]
    i,j=np.triu_indices(20,1)
    identity={n:[] for n in ("MCC globale","MCC regionale")+MODELS}
    pair={n:[] for n in identity};donors=[];hashes={}
    for row in records:
        q=row["query_id"]
        native=(closed.OUT/"geometry/validation/native"/(q+".npz") if split=="validation" else ROOT/'outputs/ferrara_transfer_v2/native'/(q+".npz"))
        hashes[str(native.relative_to(ROOT))]=closed.transfer.sha(native)
        with np.load(native) as z:m=z["mcc"]
        identity["MCC globale"].append(m[0]);identity["MCC regionale"].append(m[1:].max(0,initial=0))
        pair["MCC globale"].append(np.where(np.minimum(m[0,i],m[0,j])>0,m[0,i]+m[0,j],0))
        pair["MCC regionale"].append(closed.transfer.pair_scores(m[1:],i,j,True))
        for name in MODELS:
            path=(VAL if split=="validation" else TEST)/name/"scores"/(q+".npz")
            hashes[str(path.relative_to(ROOT))]=closed.transfer.sha(path)
            with np.load(path) as z:raw=z["scores"]
            assert raw.shape==m.shape
            identity[name].append(raw[1:].max(0,initial=-np.inf))
            pair[name].append(closed.transfer.pair_scores(raw[1:],i,j))
        donors.append([ids.index(int(row[key])) for key in ("finger_a","finger_b")])
    identity={k:np.asarray(v,dtype=float) for k,v in identity.items()};pair={k:np.asarray(v,dtype=float) for k,v in pair.items()}
    for name,c in choices.items():
        g,n=c["geometry"],c["neural"];config=c["families"][c["selected_family"]]["config"]
        assert config["family"] in ("Z-score","Min-max")
        p=closed.ingredients(pair[g],pair[n]);s,v,_=closed.apply(p,config)
        pair[name]=np.where(v,s,-3.)
        a,_=closed.scaled(identity[g],config["family"]);b,available=closed.scaled(identity[n],config["family"])
        w=config["geometry_weight"];identity[name]=np.where(available[:,None],w*a+(1-w)*b,a)
    donors=np.asarray(donors);truth=previous.helpers.finger.truth_matrix(donors)
    shared=truth[:,i].astype(int)+truth[:,j].astype(int);labels=shared==2
    assert np.all(labels.sum(1)==1) and np.all((shared==1).sum(1)==36)
    return identity,pair,donors,truth,labels,shared,hashes


def main():
    OUT.mkdir(exist_ok=True)
    all_choices=closed.read(VAL/"fusion_validation_choices.json");choices={name:all_choices[name] for name in MIXES}
    files=[Path(__file__),Path(previous.__file__),Path(previous.helpers.finger.__file__),Path(previous.helpers.pair.__file__),
           VAL/"fusion_validation_choices.json",VAL/"fusion_protocol.json",TEST/'protocol.json']
    closed.freeze(OUT/'protocol.json',dict(methods=["MCC globale","MCC regionale",*MODELS,*MIXES],
        scenarios=["single registered / chimera presented","chimera registered / single presented","declared pair A+B"],
        note="first two same numerical scores; search always on chimera, not independent physical directions",
        calibration="validation only; claim caps .1/1/5%; pair nearest empirical EER threshold",
        fusion="closed-set validation-selected families and weights; per-identity z-score/minmax for finger claims",
        comparison="include both global mixes to cover union of closed/open-set candidates; no test selection",
        hashes={str(p.relative_to(ROOT)):closed.transfer.sha(p) for p in files}))
    identity,pairs,donors,truth,labels,shared,hashes=collect("validation",choices)
    closed.freeze(OUT/"hash_validation.json",hashes)
    calibration={}
    for name in identity:
        x=np.sort(identity[name][~truth]);x=x[np.isfinite(x)]
        claims={}
        for cap in previous.CAPS:
            t=float(np.nextafter(x[-int(cap*(~truth).sum())-1],np.inf))
            m=previous.helpers.finger.metric(identity[name],donors,t)
            assert m["outsider_claims_accepted"]<=int(cap*m["outsider_claims"])
            claims[str(cap)]=dict(threshold=t,validation=m)
        s=previous.finite_pair(pairs[name]);fmr,fnmr,thresholds,index=previous.helpers.pair.curve(labels.ravel(),s.ravel())
        t=float(thresholds[index]);assert np.isfinite(t)
        calibration[name]=dict(finger=claims,pair_threshold=t,pair_validation=previous.helpers.pair.summarize(labels,s,shared,t))
    closed.freeze(OUT/'validation_thresholds.json',calibration)
    print('Thresholds frozen on validation; reading cached test scores.',flush=True)
    identity,pairs,donors,truth,labels,shared,hashes=collect("test",choices)
    closed.freeze(OUT/"hash_test.json",hashes)
    results={};curves_pair={};curves_finger={}
    for name,c in calibration.items():
        entry=dict(finger={})
        for cap,p in c["finger"].items():entry["finger"][cap]=dict(**p,test=previous.helpers.finger.metric(identity[name],donors,p["threshold"]))
        s=previous.finite_pair(pairs[name]);entry["pair"]=dict(threshold=c["pair_threshold"],validation=c["pair_validation"],
            test=previous.helpers.pair.summarize(labels,s,shared,c["pair_threshold"]))
        fmr,fnmr,_,_=previous.helpers.pair.curve(labels.ravel(),s.ravel());curves_pair[name]=(fmr,fnmr)
        fs=previous.finite_pair(identity[name]);fmr,fnmr,_,index=previous.helpers.pair.curve(truth.ravel(),fs.ravel())
        curves_finger[name]=(fmr,fnmr);entry["finger_eer_test"]=float((fmr[index]+fnmr[index])/2)
        results[name]=entry
    closed.transfer.write(OUT/'results.json',results)
    previous.OUT=OUT;previous.draw(curves_pair,"ROC_DET_pairs.png");previous.draw(curves_finger,"ROC_DET_finger.png")
    lines=['# Pretrained verification — corrected Ferrara generator', "",
        'Thresholds calibrated on1,441 validation chimeras and applied unchanged to1,489 test chimeras;79 and31 failures separate. DMD++, AFR-Net reproduction, four MCC fusions and two MCC references. No new training, inference or matching. Techniques/weights retained from closed-set validation, not reselected for verification.', "",
        '## Scenarios1 and2: chimera–finger comparisons', "",
        'Enroll individual fingerprints/present a chimera, or enroll a chimera/present individual fingerprints: two interpretations of the same numeric simulation, always searching regions on the chimera. Not independent experiments with an inverted matcher or physical sensor tests. Max over scans5–8 and candidate regions per finger; no true masks.', "",
        'Claim fusions combine identity scores normalized across20 fingers with closed-set validation techniques/weights; declared-pair verification retains pair scores. These scores are not calibrated probabilities.']
    for cap in ("0.01","0.001","0.05"):
        lines += ["",f"### Validation outsider cap {100*float(cap):g}%", "",
                  '| Method | Donor claims accepted ↑ | Chimeras accepted for both ↑ | Outsider claims accepted ↓ |', '|---|---:|---:|---:|']
        for name,e in results.items():
            m=e["finger"][cap]["test"]
            cells=[f'{m[a]}/{m[b]} ({100*m[a]/m[b]:.2f}%)' for a,b in (("donor_claims_accepted","donor_claims"),("both","chimeras"),("outsider_claims_accepted","outsider_claims"))]
            lines.append('| '+name+" | "+" | ".join(cells)+" |")
    lines += ["", "High first/second columns indicate identity retention but also double-access vulnerability. Outsider acceptance should be low. Validation caps are not test guarantees. This is not the paper's per-acquisition DAR.", "",
              '## Scenario3: declared pair A+B', "",
              '190 correlated claims per chimera:1 genuine,36 incorrect sharing one donor,153 sharing neither. Test EER is descriptive; FMR/FNMR use original validation thresholds. Lower is better for all three.', "",
              '| Method | EER test ↓ | FMR test ↓ | FNMR test ↓ | EER with one shared donor ↓ |', '|---|---:|---:|---:|---:|']
    for name,e in results.items():
        s=e["pair"]["test"];m=s["tutte"]
        cells=[f'{100*m[k]:.2f}%' for k in ("EER","FMR","FNMR")]+[f'{100*s["un_donatore_condiviso"]["EER"]:.2f}%']
        lines.append('| '+name+" | "+" | ".join(cells)+" |")
    lines += ["", "![ROC DET coppie](ROC_DET_pairs.png)", "", '![Finger ROC/DET](ROC_DET_finger.png)', "",
              'Previously observed test, supplementary evaluation. Do not recalibrate from these results. Pretrained models are declared adaptations, not full paper-pipeline reproductions. JIPNet excluded for computational cost. These metrics do not measure generator realism.']
    (OUT/"REPORT.md").write_text("\n".join(lines)+"\n")
    print(f"THREE SCENARIOS COMPLETED: {OUT/'REPORT.md'}",flush=True)


if __name__=="__main__":main()
