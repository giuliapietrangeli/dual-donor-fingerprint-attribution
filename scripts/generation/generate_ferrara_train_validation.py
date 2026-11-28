"""Generate frozen Ferrara v2 training/validation images and donor provenance only."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
from time import monotonic

import cv2
import numpy as np
from PIL import Image

import ferrara_image_v2 as generator

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT/'data/protocol_a_v1'
OUT = ROOT/'outputs/generation/ferrara_train_validation_v2'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    tmp.replace(path)


def plans():
    # Match the already evaluated corrected test generator, without reading test images.
    test_protocol = read(ROOT/'outputs/ferrara_comparison_v2/protocol.json')
    assert test_protocol["parameters"] == json.loads(json.dumps(generator.PARAMETERS))
    for path in (Path(generator.__file__), Path(generator.orientations.__code__.co_filename)):
        assert sha(path) == test_protocol["hashes"][str(path.relative_to(ROOT))], path
    with (DATA/'pair_plan.csv').open() as stream:
        all_rows = list(csv.DictReader(stream))
    groups = {split: [r for r in all_rows if r["split"] == split] for split in ("train", "validation")}
    fingers = {}
    for split, count in (("train", 60), ("validation", 20)):
        rows = groups[split]
        ids = {r["finger_a"] for r in rows}
        assert len(ids) == count and len(rows) == count*(count-1)*4
        assert {(r["finger_a"],r["finger_b"],r["scan"]) for r in rows} == {
            (a,b,str(s)) for a in ids for b in ids if a != b for s in range(1,5)}
        assert len({r["query_id"] for r in rows}) == len(rows)
        fingers[split] = ids
    test_ids = {r["finger_a"] for r in all_rows if r["split"] == "test"}
    assert not fingers["train"] & fingers["validation"]
    assert not (fingers["train"] | fingers["validation"]) & test_ids
    with (DATA/'images.csv').open() as stream:
        images = {r["path"]:r for r in csv.DictReader(stream)}
    sources = {}
    for rows in groups.values():
        for row in rows:
            for key, finger in (("source_a", "finger_a"), ("source_b", "finger_b")):
                r = images[row[key]]
                assert r["split"] == row["split"] and r["finger"] == row[finger]
                assert r["scan"] == row["scan"] and r["active"] == "1"
                sources[row[key]] = r["sha256"]
    assert len(sources) == 320
    for path, expected in sources.items():
        assert sha(ROOT/path) == expected, path
    return groups, sources


def initialize():
    cv2.setNumThreads(1)


@lru_cache(maxsize=32)
def image(path):
    with Image.open(ROOT/path) as im:
        return np.asarray(im.convert("L"), np.float32)


def annotations(a, b, pixels, info):
    """Reconstruct exact donor weights at native size; never use recognition scores."""
    ta, ra = generator.orientations(a)
    tb, rb = generator.orientations(b)
    matrix = np.asarray(info["transform"])
    _, qb = generator.transport(tb, rb, matrix, a.shape)
    common = (ra > 0) & (qb > 0)
    aligned = cv2.warpAffine(b, matrix, a.shape[::-1], borderValue=255)
    cx, cy = info["center"]
    angle = np.deg2rad(info["cut_degrees"])
    yy, xx = np.indices(a.shape)
    weight = np.clip(.5+((xx-cx)*np.sin(angle)+(yy-cy)*np.cos(angle))/60, 0, 1)
    alpha = weight if info["positive_source"] == "A" else 1-weight
    reconstructed = np.where(common, a*alpha+aligned*(1-alpha), 255).round().astype("uint8")
    np.testing.assert_array_equal(pixels, reconstructed)
    region = np.zeros(a.shape, np.uint8)
    region[common] = 3
    region[common & (alpha == 1)] = 1
    region[common & (alpha == 0)] = 2
    alpha = np.where(common, alpha, 0).astype(np.float32)
    return alpha, region


def generate_case(task):
    row, output = task
    output = Path(output)
    record = output/"cases"/(row["query_id"]+".json")
    if record.exists():
        saved = read(record)
        if saved["status"] == "generated":
            assert sha(output/saved["image"]) == saved["image_sha256"]
            assert sha(output/saved["annotation"]) == saved["annotation_sha256"]
        return saved
    a, b = image(row["source_a"]), image(row["source_b"])
    try:
        pixels, info = generator.generate(a, b)
    except ValueError as error:
        saved = dict(row, status="generation_failed", reason=str(error))
    else:
        alpha, region = annotations(a, b, pixels, info)
        dest = output/"images"/(row["query_id"]+".png")
        annotation = output/"annotations"/(row["query_id"]+".npz")
        tmp = dest.with_suffix(".tmp")
        Image.fromarray(pixels).save(tmp, format="PNG", dpi=(500,500))
        tmp.replace(dest)
        tmp = annotation.with_suffix(".tmp")
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, alpha_a=alpha, region=region)
        tmp.replace(annotation)
        saved = dict(row, status="generated", image=str(dest.relative_to(output)),
                     annotation=str(annotation.relative_to(output)), image_sha256=sha(dest),
                     annotation_sha256=sha(annotation), generator_info=info,
                     pure_pixels_a=int((region==1).sum()), pure_pixels_b=int((region==2).sum()))
    write(record, saved)
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--check", action="store_true", help="one real pair per split; isolated preflight output")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.check and args.generate:
        parser.error('Choose --check or --generate')
    if not 1 <= args.workers <= 4:
        parser.error("workers deve essere tra 1 e 4")
    groups, sources = plans()
    print('Protocol verified:60 training fingers/14,160 attempts;20 validation fingers/1,520 attempts. No training or recognition.', flush=True)
    if not args.generate and not args.check:
        return
    output_root = OUT/"preflight" if args.check else OUT
    output_root.mkdir(parents=True, exist_ok=True)
    deps = [Path(__file__), Path(generator.__file__), Path(generator.orientations.__code__.co_filename),
            DATA/'pair_plan.csv', DATA/'images.csv', ROOT/'scripts/third_party/nbis/bin/mindtct',
            ROOT/'outputs/ferrara_comparison_v2/protocol.json']
    plan = dict(generator=generator.PARAMETERS, initialization="no model; generation only",
                splits=dict(train=60, validation=20), scans=[1,2,3,4], preflight=args.check,
                annotations="native alpha for donor A; region 0 background,1 pure A,2 pure B,3 mixed; train provenance, not inference input",
                policy="all frozen ordered pairs; failures retained; no selection by recognition",
                hashes={str(p.relative_to(ROOT)):sha(p) for p in deps}, sources=sources)
    protocol_path = output_root/'protocol.json'
    if protocol_path.exists() and read(protocol_path) != json.loads(json.dumps(plan)):
        raise ValueError('Protocol or code changed: do not mix versions')
    write(protocol_path, plan)
    for split, rows in groups.items():
        selected = rows[:1] if args.check else rows
        output = output_root/split
        for name in ("cases", "images", "annotations"):
            (output/name).mkdir(parents=True, exist_ok=True)
        start = monotonic()
        pending = [r for r in selected if not (output/"cases"/(r["query_id"]+".json")).exists()]
        print(f"{split}: {len(selected)} attempts, {len(pending)} still to generate", flush=True)
        done = 0
        with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize) as pool:
            # Bounded work queue: every result is persisted before it is returned.
            for offset in range(0,len(pending),32):
                for result in pool.map(generate_case, ((r,str(output)) for r in pending[offset:offset+32])):
                    done += 1
                    if done%20 == 0 or done == len(pending):
                        elapsed = monotonic()-start
                        remaining = elapsed/done*(len(pending)-done)
                        print(f"{split}: new {done}/{len(pending)} | {elapsed/60:.1f} min | estimated remaining {remaining/60:.1f} min", flush=True)
        records = [generate_case((r,str(output))) for r in selected]
        write(output/"manifest.json", records)
        counts = Counter(r["status"] for r in records)
        metrics = dict(attempts=len(records), generated=counts["generated"], failed=counts["generation_failed"],
                       failure_reasons=dict(Counter(r["reason"] for r in records if r["status"] != "generated")),
                       no_pure_region=sum(r["status"]=="generated" and min(r["pure_pixels_a"],r["pure_pixels_b"])==0 for r in records))
        write(output/'metrics.json', metrics)
        print(f"{split}: {metrics}", flush=True)
    print(f"GENERATION COMPLETED: {output_root}. No training started.", flush=True)


if __name__ == "__main__":
    main()
