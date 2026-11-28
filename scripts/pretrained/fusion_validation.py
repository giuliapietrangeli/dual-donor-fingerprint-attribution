"""Validation-only fusion grid for frozen external regional fingerprint models."""
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/evaluation'))
import ferrara_network_fusion as benchmark

OUT=ROOT/'outputs/pretrained_validation_v1'
MODELS=("DMDpp","AFRNet")


def main():
    selection=benchmark.read(benchmark.NIGHT/"completed.json")
    rows=benchmark.rows("validation")
    matrices,targets,donors,ids,hashes=benchmark.load("validation",rows,selection)
    i,j=np.triu_indices(20,1)
    for name in MODELS:
        assert (OUT/name/'results.json').exists(),f"Validation incomplete: {name}"
        values=[]
        for row in rows:
            path=OUT/name/"scores"/(row["query_id"]+".npz")
            with np.load(path) as z:s=z["scores"]
            values.append(benchmark.transfer.pair_scores(s[1:],i,j))
            hashes[str(path.relative_to(ROOT))]=benchmark.transfer.sha(path)
        matrices[name]=np.asarray(values)
    matrices={k:matrices[k] for k in benchmark.GEOMETRY+MODELS}
    benchmark.NEURAL=MODELS
    dependencies=[Path(__file__),Path(benchmark.__file__),*[OUT/name/'protocol.json' for name in MODELS]]
    benchmark.freeze(OUT/"fusion_protocol.json",dict(validation_only=True,models=list(MODELS),grid=benchmark.GRID,
        hashes={str(p.relative_to(ROOT)):benchmark.transfer.sha(p) for p in dependencies}))
    benchmark.freeze(OUT/"hash_fusioni_validation.json",hashes)
    baselines=benchmark.baselines(matrices,targets)
    choices=benchmark.choose(matrices,targets,donors,ids)
    benchmark.transfer.write(OUT/"fusion_validation_choices.json",choices)
    lines=['# Pretrained models: corrected Ferrara validation only', "",
        '1,441 generated chimeras from1,520 attempts. External weights frozen; no training/test. DMD++ and the AFR-Net reproduction are adapted to our regional search; these results do not reproduce their original paper protocols. JIPNet was stopped for computational cost and has no completed accuracy result.', "",
        '## Standalone methods — pair rank, higher is better', "",
        '| Method | Rank1 | Rank3 | Rank5 | Rank10 |', '|---|---:|---:|---:|---:|']
    for name,m in baselines.items():
        cells=[f'{100*m["ranks"][str(k)]/m["total"]:.2f}%' for k in (1,3,5,10)]
        lines.append('| '+name+" | "+" | ".join(cells)+" |")
    lines += ["", '## Fusions selected on validation', "",
              '| Combination | Tecnica | Rank1 | Rank3 | Rank5 | Rank10 |', '|---|---|---:|---:|---:|---:|']
    for name,c in choices.items():
        family=c["selected_family"];entry=c["families"][family];m=entry["validation"]
        config=entry["config"]
        label=family+(f' geometria {100*config["geometry_weight"]:g}%' if "geometry_weight" in config else "")
        cells=[f'{100*m["ranks"][str(k)]/m["total"]:.2f}%' for k in (1,3,5,10)]
        lines.append('| '+name+" | "+label+" | "+" | ".join(cells)+" |")
    lines += ["", 'Validation-developed configurations are not independent estimates. Logistic fusion uses out-of-fold predictions by source-donor groups, with a shared gallery. Endpoint weights are included: a winner with zero neural weight does not demonstrate a pretrained contribution. Discuss and freeze choices before test.']
    (OUT/"REPORT.md").write_text("\n".join(lines)+"\n")
    print(f"VALIDATION AND FUSIONS COMPLETED: {OUT/'REPORT.md'}. Test NOT executed.",flush=True)


if __name__=="__main__":main()
