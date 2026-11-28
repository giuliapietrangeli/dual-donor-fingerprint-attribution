"""Three declared-claim scenarios using frozen new Ferrara neural/geometry scores."""
import argparse
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

import ferrara_network_fusion as closed
import verification_support as helpers

ROOT=closed.ROOT
OUT=ROOT/'outputs/ferrara_network_verification_v1'
CAPS=(.001,.01,.05)


def collect(split,selection,choices):
    records=closed.rows(split)
    pair_scores,targets,donors,ids,hashes=closed.load(split,records,selection)
    identity={name:[] for name in closed.GEOMETRY+closed.NEURAL}
    for row in records:
        q=row["query_id"]
        native=(closed.OUT/"geometry/validation/native"/(q+".npz") if split=="validation" else
                ROOT/'outputs/ferrara_transfer_v2/native'/(q+".npz"))
        with np.load(native) as z:n,m=z["nbis"],z["mcc"]
        for name,raw in (("NBIS",n),("MCC",m)):
            identity[name+" globale"].append(raw[0])
            identity[name+" regionale"].append(raw[1:].max(0,initial=0))
        for name in closed.NEURAL:
            path=(ROOT/selection[name]["best_validation_folder"]/"validation_scores"/(q+".npz") if split=="validation" else
                  closed.OUT/"test_inference/scores"/(q+".npz"))
            with np.load(path) as z:raw=z["scores"] if split=="validation" else z["dual" if name=="DualeOverlap" else "fragments"]
            identity[name].append(raw.max(axis=(0,1),initial=-np.inf))
    identity={k:np.asarray(v,dtype=float) for k,v in identity.items()}
    for name,c in choices.items():
        g,n=c["geometry"],c["neural"]
        config=c["families"][c["selected_family"]]["config"]
        p=closed.ingredients(pair_scores[g],pair_scores[n])
        scores,valid,_=closed.apply(p,config)
        pair_scores[name]=np.where(valid,scores,-3.)
        assert config["family"] in ("Z-score","Min-max","Selettiva"),'New technique: define the chimera–finger score first'
        if config["family"]=="Selettiva":
            top=np.sort(pair_scores[g],axis=1)[:,-2:]
            margin=(top[:,1]-top[:,0])/np.maximum(np.abs(top[:,1]),1e-8)
            a,_=closed.scaled(identity[g],"Z-score");b,available=closed.scaled(identity[n],"Z-score")
            gate=(margin<=config["margin"])&available
            w=config["neural_weight"]
            identity[name]=np.where(gate[:,None],(1-w)*a+w*b,identity[g])
        else:
            a,_=closed.scaled(identity[g],config["family"]);b,available=closed.scaled(identity[n],config["family"])
            w=config["geometry_weight"]
            identity[name]=np.where(available[:,None],w*a+(1-w)*b,a)
    donors=np.array([[ids.index(a),ids.index(b)] for a,b in donors])
    truth=helpers.finger.truth_matrix(donors)
    i,j=np.triu_indices(20,1)
    shared=truth[:,i].astype(int)+truth[:,j].astype(int)
    labels=shared==2
    assert np.all(labels.sum(1)==1) and np.all((shared==1).sum(1)==36)
    return identity,pair_scores,donors,truth,labels,shared,records,hashes


def finite_pair(values):
    return np.where(np.isfinite(values),values,-3.)


def draw(curves,name):
    fig,axes=plt.subplots(1,2,figsize=(13,6))
    for index,(method,(fmr,fnmr)) in enumerate(curves.items()):
        color=plt.get_cmap("tab20")(index)
        axes[0].plot(fmr,1-fnmr,label=method,color=color)
        axes[1].plot(norm.ppf(np.clip(fmr,1e-5,1-1e-5)),norm.ppf(np.clip(fnmr,1e-5,1-1e-5)),color=color)
    axes[0].set(xlabel="FMR",ylabel='Genuine comparisons accepted',title="ROC test")
    ticks=np.array([.001,.01,.05,.1,.2,.4,.6,.8,.95])
    axes[1].set(xticks=norm.ppf(ticks),yticks=norm.ppf(ticks),xticklabels=[f"{100*t:g}" for t in ticks],
                yticklabels=[f"{100*t:g}" for t in ticks],xlabel="FMR (%)",ylabel="FNMR (%)",title="DET test")
    for ax in axes:ax.grid(alpha=.2)
    fig.legend(loc="lower center",ncol=3,fontsize=7)
    fig.tight_layout(rect=(0,.24,1,1));fig.savefig(OUT/name,dpi=160);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--run",action="store_true");args=parser.parse_args()
    choices=closed.read(closed.OUT/'validation_choices.json')
    selection=closed.read(closed.NIGHT/"completed.json")
    assert len(choices)==8
    if not args.run:
        print('14 methods: six standalone, eight fusions. Use --run; no training or new matching.');return
    OUT.mkdir(exist_ok=True)
    dependencies=[Path(__file__),Path(closed.__file__),Path(helpers.finger.__file__),Path(helpers.pair.__file__),
                  closed.OUT/'validation_choices.json',closed.OUT/'protocol.json',closed.NIGHT/"completed.json"]
    closed.freeze(OUT/'protocol.json',dict(methods=list(closed.GEOMETRY+closed.NEURAL)+list(choices),
        scenarios=["chimera registered / finger presented","finger registered / chimera presented","declared pair A+B"],
        directional_note="first two share the same scores; regional search always on chimera; not independent reversed matcher calls",
        finger_score="max across query regions/heads and reference scans; scalar claim fusion with fixed closed-set weights",
        pair_score="exact frozen closed-set pair-score rules; conservative -3 sentinel for absent neural scores",
        finger_calibration="per-method validation outsider-claim cap .1/1/5%; no weight search",
        pair_calibration="nearest empirical EER point on validation; same threshold on test",
        scope="supplementary already observed test; no new training",
        hashes={str(p.relative_to(ROOT)):closed.transfer.sha(p) for p in dependencies}))
    identity,pairs,donors,truth,labels,shared,records,hashes=collect("validation",selection,choices)
    closed.freeze(OUT/"hash_validation.json",hashes)
    calibrations={}
    for name in identity:
        x=np.sort(identity[name][~truth]);x=x[np.isfinite(x)]
        assert len(x)>0
        thresholds={str(cap):float(np.nextafter(x[-int(cap*(~truth).sum())-1],np.inf)) for cap in CAPS}
        fp={}
        for cap,t in thresholds.items():
            m=helpers.finger.metric(identity[name],donors,t)
            assert m["outsider_claims_accepted"]<=int(float(cap)*m["outsider_claims"])
            fp[cap]=dict(threshold=t,validation=m)
        score=finite_pair(pairs[name])
        fmr,fnmr,t,index=helpers.pair.curve(labels.ravel(),score.ravel())
        threshold=float(t[index]);assert np.isfinite(threshold)
        calibrations[name]=dict(finger=fp,pair_threshold=threshold,
                                pair_validation=helpers.pair.summarize(labels,score,shared,threshold))
    closed.freeze(OUT/'validation_thresholds.json',calibrations)
    print('Thresholds fixed on validation. Evaluating test.',flush=True)
    identity,pairs,donors,truth,labels,shared,records,hashes=collect("test",selection,choices)
    closed.freeze(OUT/"hash_test.json",hashes)
    results={};pair_curves={};finger_curves={}
    for name,c in calibrations.items():
        entry=dict(finger={},pair={})
        for cap,x in c["finger"].items():
            entry["finger"][cap]=dict(**x,test=helpers.finger.metric(identity[name],donors,x["threshold"]))
        scores=finite_pair(pairs[name])
        entry["pair"]=dict(threshold=c["pair_threshold"],validation=c["pair_validation"],
                           test=helpers.pair.summarize(labels,scores,shared,c["pair_threshold"]))
        fmr,fnmr,_,_=helpers.pair.curve(labels.ravel(),scores.ravel());pair_curves[name]=(fmr,fnmr)
        fs=np.where(np.isfinite(identity[name]),identity[name],-3.)
        fmr,fnmr,_,idx=helpers.pair.curve(truth.ravel(),fs.ravel());finger_curves[name]=(fmr,fnmr)
        entry["finger_eer_test"]=float((fmr[idx]+fnmr[idx])/2)
        results[name]=entry
    closed.transfer.write(OUT/'results.json',results)
    draw(pair_curves,"ROC_DET_pairs.png");draw(finger_curves,"ROC_DET_finger.png")
    lines=['# Corrected Ferrara verification with retrained networks', "",
        'Fourteen methods, same closed-set checkpoints/weights: DualeOverlap12,000, Frammenti17,000. New thresholds calibrated only on1,441 validation chimeras;1,489 test chimeras.79/31 failures separate. No new training, matching or weight search.', "",
        '## Scenarios1 and2: chimera–finger', "",
        "Enroll a chimera and present a finger, or enroll a finger and present the chimera: two interpretations of the same numerical simulation. Regional search always operates on the chimera; not independent experiments or a physical sensor test. Claims aggregate per identity, max over scans5–8, unlike the paper's per-acquisition DAR.", "",
        'Fusions retain closed-set techniques/weights but combine per-finger scores: query-wise z-score/min-max over20 identities. Selective fusion uses the geometric pair-ranking margin to decide intervention. These are not declared-pair verification scores. Selective fusions can have query-dependent scales: good rankings do not guarantee a well-calibrated global threshold.']
    for cap in ("0.01","0.001","0.05"):
        lines += ["",f"### Tetto estranei validation {100*float(cap):g}%", "",
                  '| Method | Donor claims accepted ↑ | Chimeras accepted for both ↑ | Outsider claims accepted ↓ |', '|---|---:|---:|---:|']
        for name,e in results.items():
            m=e["finger"][cap]["test"]
            cells=[f'{m[a]}/{m[b]} ({100*m[a]/m[b]:.2f}%)' for a,b in (("donor_claims_accepted","donor_claims"),("both","chimeras"),("outsider_claims_accepted","outsider_claims"))]
            lines.append('| '+name+" | "+" | ".join(cells)+" |")
    lines += ["", 'Accepting both indicates retained identity but also access vulnerability in an access scenario. Outsider acceptance should be rare. Validation caps are not test guarantees.', "",
              '## Scenario3: declared pair A+B', "",
              '190 claims per chimera: one genuine,36 incorrect with one correct donor,153 with no correct donors. Test EER descriptive; FMR/FNMR at validation-fixed threshold. Lower is better for all.', "",
              '| Method | EER test ↓ | FMR test ↓ | FNMR test ↓ | EER with one shared donor ↓ |', '|---|---:|---:|---:|---:|']
    for name,e in results.items():
        t=e["pair"]["test"];m=t["tutte"]
        cells=[f'{100*m[k]:.2f}%' for k in ("EER","FMR","FNMR")]+[f'{100*t["un_donatore_condiviso"]["EER"]:.2f}%']
        lines.append('| '+name+" | "+" | ".join(cells)+" |")
    lines += ["", "![ROC e DET coppie](ROC_DET_pairs.png)", "", '![Finger ROC and DET](ROC_DET_finger.png)', "",
              'Better ROC approaches top-left; better DET approaches bottom-left. Comparisons share chimeras/fingers and are not independent. Previously observed test: supplementary evaluation. Do not recalibrate on test or infer generator realism from these metrics.']
    (OUT/"REPORT.md").write_text("\n".join(lines)+"\n")
    print(f"VERIFICATION COMPLETED: {OUT/'REPORT.md'}",flush=True)


if __name__=="__main__":main()
