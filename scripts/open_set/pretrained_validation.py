"""Apply the established validation-only open-set search to external descriptors."""
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path

import numpy as np

import ferrara_validation as engine

ROOT=engine.ROOT
PRETRAINED=ROOT/'outputs/pretrained_validation_v1'
OUT=ROOT/'outputs/open_set_pretrained_validation_v1'
MODELS=("DMDpp","AFRNet")


def collect(limit=None):
    rows=engine.closed.rows("validation")
    if limit:rows=rows[:limit]
    ids=engine.read(engine.closed.BASE["validation"]/"protocol.json")["fingers"]
    groups=engine.read(ROOT/'outputs/open_set_mix_validation_v1/protocol.json')["excluded_groups"]
    assert sorted(sum(groups,[]))==sorted(ids) and all(len(g)==4 for g in groups)
    values={name:[] for name in engine.closed.GEOMETRY+MODELS}
    support={name:[] for name in values}
    truth,donors,turns,queries=[],[],[],[];hashes={}
    i,j=np.triu_indices(16,1)
    for number,row in enumerate(rows,1):
        q=row["query_id"];path=engine.closed.OUT/"geometry/validation/native"/(q+".npz")
        hashes[str(path.relative_to(ROOT))]=engine.closed.transfer.sha(path)
        with np.load(path) as z:n,m=z["nbis"],z["mcc"]
        neural={}
        for model in MODELS:
            path=PRETRAINED/model/"scores"/(q+".npz")
            hashes[str(path.relative_to(ROOT))]=engine.closed.transfer.sha(path)
            with np.load(path) as z:neural[model]=z["scores"]
            assert neural[model].shape==n.shape
        for turn,excluded in enumerate(groups):
            keep=[k for k,finger in enumerate(ids) if finger not in excluded];local=[ids[k] for k in keep]
            pair=tuple(sorted((int(row["finger_a"]),int(row["finger_b"]))))
            truth.append([f in pair for f in local]);donors.append(pair);turns.append(turn);queries.append(q)
            for name,raw in (("NBIS",n[:,keep]),("MCC",m[:,keep])):
                g=raw[0]
                values[name+" globale"].append(np.where(np.minimum(g[i],g[j])>0,g[i]+g[j],0))
                support[name+" globale"].append(g)
                values[name+" regionale"].append(engine.pair_scores(raw[1:],i,j,True))
                support[name+" regionale"].append(raw[1:].max(0,initial=0))
            for name,raw in neural.items():
                regions=raw[1:,keep].reshape(-1,2,16)
                values[name].append(engine.pair_scores(regions,i,j))
                support[name].append(regions.max(axis=(0,1),initial=-np.inf))
        if number%300==0:print(f"Cache preaddestrati validation: {number}/{len(rows)}",flush=True)
    return ({k:np.asarray(v,dtype=float) for k,v in values.items()},
            {k:np.asarray(v,dtype=float) for k,v in support.items()},np.asarray(truth,dtype=bool),donors,
            np.asarray(turns),queries,groups,hashes)


def main():
    for model in MODELS:assert (PRETRAINED/model/'results.json').exists(),model
    original_collect=engine.collect;original_out=engine.OUT
    original_models=engine.closed.NEURAL;original_freeze=engine.closed.freeze
    def freeze(path,value):
        if path==OUT/'protocol.json':
            value=dict(value,models=list(MODELS),adapter="same frozen regional score matrices as pretrained closed-set validation; no new inference",
                       pretrained_source_hashes={str(p.relative_to(ROOT)):engine.closed.transfer.sha(p) for p in
                          [Path(__file__),*[PRETRAINED/m/'protocol.json' for m in MODELS],
                           PRETRAINED/"fusion_protocol.json"]})
        return original_freeze(path,value)
    engine.collect=collect;engine.OUT=OUT;engine.closed.NEURAL=MODELS;engine.closed.freeze=freeze
    try:
        engine.main()
        path=OUT/"REPORT.md"
        if path.exists():
            text=path.read_text().replace('# Corrected Ferrara open set — validation only',
                '# Pretrained open set — corrected Ferrara validation only').replace(
                'Networks use checkpoints12,000 for DualeOverlap and17,000 for Frammenti.',
                'Models are DMD++ and the AFR-Net reproduction, with frozen external weights. JIPNet excluded for computational cost.')
            path.write_text(text)
    finally:
        engine.collect=original_collect;engine.OUT=original_out
        engine.closed.NEURAL=original_models;engine.closed.freeze=original_freeze


if __name__=="__main__":main()
