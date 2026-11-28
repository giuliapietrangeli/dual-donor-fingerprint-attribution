"""Compare frozen MCC and BOZORTH3 on the same global and regional probes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
import sys
from types import ModuleType
from zipfile import ZipFile

import numpy as np

from geometry_paths import ROOT, read_xyt

OUT = ROOT / "outputs/confronto_mcc_v1"
WHEEL = ROOT / 'scripts/third_party/mcc/afis-1.2.5-py3-none-macosx_11_0_arm64.whl'
BASES = {"validation": ROOT / "outputs/validation_a_v1",
         "test": ROOT / 'outputs/final_test_v1/nbis'}
RANKS = (1, 3, 5, 10)
WEIGHTS = (.25, .50, .75)


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def setup(split):
    global base, matcher, parameters, refs, columns, left, right, ids
    base = BASES[split]
    protocol = read(base / "protocol.json")
    ids = protocol["fingers"]
    gallery = protocol["gallery_records"]
    columns = [[i for i, r in enumerate(gallery) if int(r["finger"]) == f] for f in ids]
    left, right = np.triu_indices(len(ids), 1)
    matcher = ModuleType("afis_mcc_pinned")
    sys.modules[matcher.__name__] = matcher
    with ZipFile(WHEEL) as wheel:
        exec(compile(wheel.read("afis/algorithms/mcc.py"), str(WHEEL), "exec"), matcher.__dict__)
    parameters = matcher.MCCParams()
    refs = [cylinders(base / "gallery" / f'ref_{ref["finger"]}_{ref["scan"]}.xyt') for ref in gallery]


def cylinders(path):
    xy = read_xyt(path).astype(float)
    # MINDTCT -m1 writes a top-left origin and 2 degrees per angle unit.
    # MCC evaluates geometry in Y-up coordinates with counterclockwise radians.
    rows = np.column_stack((xy[:, 0], -xy[:, 1], -np.deg2rad(2*xy[:, 2]),
                            np.zeros(len(xy)), xy[:, 3]/100))
    return matcher.build_cylinders(rows, parameters)


def aggregate(values):
    return np.column_stack([values[:, col].max(axis=1) for col in columns])


def regional(values):
    result = np.zeros(len(left))
    for a, b in values.reshape(-1, 2, len(ids)):
        for i, j in ((left, right), (right, left)):
            x, y = a[i], b[j]
            score = np.divide(2*x*y, x+y, out=np.zeros(len(left)), where=x+y > 0)
            result = np.maximum(result, score)
    return result


def reciprocal(scores, tolerance):
    order = np.argsort(-scores, kind="stable")
    result = np.zeros(len(scores))
    start = 0
    while start < len(order) and scores[order[start]] > 0:
        end = start + 1
        while end < len(order) and scores[order[end]] > 0 and scores[order[start]]-scores[order[end]] <= tolerance:
            end += 1
        result[order[start:end]] = 1/(60+end)
        start = end
    return result


def score(task):
    q, output = task
    dest = output / "cases" / (q + ".json") if output else None
    if dest and dest.exists():
        return read(dest)
    case = read(base / "cases" / (q + ".json"))
    probes = [case["global_probe"], *(p["probe"] for p in case["region_template_indices"])]
    targets = sorted(ids.index(int(f)) for f in case["targets"])
    target = int(np.flatnonzero((left == targets[0]) & (right == targets[1]))[0])
    native = aggregate(np.asarray(case["reference_scores"], dtype=float)[probes])
    matched = {}
    for i in dict.fromkeys(probes):
        probe = cylinders(base / case["probe_paths"][i])
        matched[i] = [matcher.match_cylinder_sets(probe, ref, parameters).score for ref in refs]
    mcc = aggregate(np.asarray([matched[i] for i in probes]))

    scores = {}
    for name, matrix in (("BOZORTH3", native), ("MCC", mcc)):
        g = matrix[0]
        scores[name + " globale"] = np.where(np.minimum(g[left], g[right]) > 0, g[left]+g[right], 0)
        scores[name + " regionale"] = regional(matrix[1:])
    for scope in ("globale", "regionale"):
        a = reciprocal(scores[f"BOZORTH3 {scope}"], 1e-12)
        b = reciprocal(scores[f"MCC {scope}"], 1e-7)
        for w in WEIGHTS:
            scores[f"RRF {scope} MCC {w:.0%}"] = (1-w)*a+w*b

    result = {}
    for name, values in scores.items():
        tolerance = 1e-7 if name.startswith("MCC") else 1e-12
        result[name] = int(np.count_nonzero(values >= values[target]-tolerance)) if values[target] > 0 else None
    if dest:
        write(dest, result)
    return result


def evaluate(split, limit):
    source = BASES[split]
    rows = [r for r in read(source / "fusioni.json") if r["status"] == "generated"]
    rows = rows[:limit] if limit else rows
    output = None if limit else OUT / split
    if output:
        (output / "cases").mkdir(parents=True, exist_ok=True)
        protocol = {"split": split, "queries": len(rows), "weights_mcc": WEIGHTS,
                    "hashes": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in (Path(__file__), WHEEL, source/"protocol.json", source/"fusioni.json")}}
        path = output / "protocol.json"
        if path.exists() and read(path) != json.loads(json.dumps(protocol)):
            raise ValueError('Protocol differs from saved cases')
        write(path, protocol)
    totals = {}
    with ProcessPoolExecutor(max_workers=4, initializer=setup, initargs=(split,)) as pool:
        for n, result in enumerate(pool.map(score, ((r["query_id"], output) for r in rows)), 1):
            for name, r in result.items():
                counts = totals.setdefault(name, dict.fromkeys(map(str, RANKS), 0))
                for k in counts:
                    counts[k] += r is not None and r <= int(k)
            if n % 25 == 0 or n == len(rows):
                print(f"{split}: {n}/{len(rows)}", flush=True)
    return dict(total=len(rows), ranks=totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    validation = evaluate("validation", 2 if args.check else None)
    print(json.dumps(validation), flush=True)
    if args.check:
        return
    winners = [max((m for m in validation["ranks"] if m.startswith(f"RRF {scope}")),
                   key=lambda m: validation["ranks"][m]["1"]) for scope in ("globale", "regionale")]
    write(OUT / "validation_choice.json", winners)
    test = evaluate("test", None)
    test["ranks"] = {m: c for m,c in test["ranks"].items() if not m.startswith("RRF") or m in winners}
    write(OUT / 'results.json', dict(validation=validation, test=test, fusioni=winners))
    print(json.dumps(test), flush=True)


if __name__ == "__main__":
    main()
