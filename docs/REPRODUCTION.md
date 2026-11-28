# Reproduction and stage ordering

## Scope of the release

This is a source-only extraction of the maintained corrected Ferrara-v2 project. It does **not** contain the private biometric inputs, templates, embeddings, score matrices or checkpoints. Installing the package validates code availability; it does not reproduce a table by itself. Two distinct workflows are supported:

1. **Replay/use completed artifacts:** privately import the matching run artifacts, use the demo, read frozen choices and compare saved scores. Original artifact source hashes remain historical provenance and are not rewritten.
2. **Regenerate a new run:** obtain the dataset/native tools, prepare the protocol/gallery, generate corrected chimeras, explicitly train/evaluate and save new run protocols. A new hardware/software outcome is not guaranteed to match reported numbers. Do this in a separate checkout from imported frozen artifacts.

Some original evaluation scripts intentionally assert checkpoint steps and reported validation counts; they are regression guards for the documented run, not a general hyperparameter tuner. A different checkpoint or generator success count requires an explicitly versioned new experiment, not deleting assertions until results look good. Exact source-only end-to-end regeneration was not executed during release preparation because it would require excluded assets and new training.

## 1. Main data and generator

Use `tools/prepare_inputs.py` as documented in README. The manifest records all800 original acquisitions, active duplicate exclusion, fingerprint hashes,60/20/20 finger split, source scans1–4 and gallery scans5–8. It certifies finger disjointness only. Metadata contains finger IDs, not subject identities or biometric descriptors.

`tools/generate.py --split all --check` runs at most one planned pair per split in a separate preflight folder. Full generation uses the exact maintained generator functions and preserves failed attempts. Main generation uses14,160 training and1,520 each validation/test planned ordered attempts; the reported successful counts are13,550/1,441/1,489. No source-label masks are passed to inference.

## 2. Identifiers and geometry

```sh
python tools/run_stage.py train-identifiers -- --train
python tools/run_stage.py extend-identifiers -- --train
python tools/score_geometry.py --split validation --workers 2
python tools/score_geometry.py --split test --workers 2
python tools/run_stage.py closed-set -- --run
```

The first training phase creates6,000 DualeOverlap and2,000 fragment updates; continuation restores optimizer/RNG state and alternates blocks up to the fixed maximum with validation early stopping. Best checkpoints are preserved. These original routines explicitly require Apple MPS. No training starts without the explicit `--train` flag.

The closed-set stage consumes generated manifests, gallery templates, final training metadata, selected checkpoints/validation scores and native query matrices. It selects fusion configurations on validation before test inference. Public `configs/frozen/` is a record of choices from the reported experiment; do not copy it over a different run's newly selected choices and claim an independent selection.

## 3. Open set and declared claims

After closed-set geometry/neural matrices are complete:

```sh
python tools/run_stage.py open-validation -- --run
python tools/run_stage.py open-test -- --run
python tools/run_stage.py reject-validation -- --run
python tools/run_stage.py reject-test -- --run
python tools/run_stage.py verification -- --run
```

Consult each stage's `--help`: original per-stage flags remain explicit, and some analysis scripts execute immediately with complete cached inputs rather than using `--run`. Run the validation stage before its matching test stage. Five rounds exclude four gallery identities each. They are overlapping evaluations, not five independent replications. Verification metrics are different from open-set identification; do not interchange FMR, FPIR, exact-set recovery, DAR and pair EER.

## 4. Pretrained adapters (optional)

Obtain the DMD and JIPNet distributions/declared checkpoints separately. AFR-Net here is the reproduction distributed in JIPNet, not the official model relabeled. The expensive JIPNet pair-matcher experiment is not an exposed release stage.

```sh
python tools/run_stage.py pretrained-dmd -- --run
python tools/run_stage.py pretrained-afr -- --run
python tools/run_stage.py pretrained-fusion -- --run
python tools/run_stage.py pretrained-test -- --run
python tools/run_stage.py pretrained-open-validation -- --run
python tools/run_stage.py pretrained-open-test -- --run
python tools/run_stage.py pretrained-verification -- --run
```

Adapters run in separate processes to avoid third-party packages both named `models`. Vendor modules and weights are excluded; refer to their own requirements/licenses. These are regional/task adaptations and not claims of reproducing the complete original system's performance.

## 5. Detector and controls

```sh
python tools/run_stage.py detector-ml -- --run
python tools/run_stage.py detector-trees -- --run
python tools/run_stage.py detector-cnn -- --train
python tools/run_stage.py detector-test
python tools/run_stage.py detector-crop -- --train
python tools/run_stage.py detector-crop-test
```

Main generated train/validation images and contribution annotations are prerequisites. The detector is a separate single-image task; controls reduce footprint/alignment shortcuts but do not eliminate every blending/sensor artifact. Thresholds are calibrated on validation and transferred unchanged. `detector-perturbations` and `detector-diagnosis` are post-hoc diagnostics, not new independent tests.

## 6. External transfer and diagnostics

The external stages expect lawful FVC2000 DB2_A/DB4_A originals in the original relative folder layout. Start with `external-authentic`, then `external-generate`, `external-closed`, `external-open`. Use `--help` to inspect explicit run flags; expensive native matching is not performed by setup. Detector counterparts are `detector-external`, `detector-crop-external` and `detector-roc`.

`statistics`, `attention`, `off-grid` and `audit-detector` consume the completed current outputs. Statistical dependencies between chimeras sharing donors and between overlapping open rounds must be retained. Off-grid is a small validation pilot, not evidence for all possible geometries.

## 7. Paired seed ablations

`ablation-overlap` builds the original paired seed42 validation comparison. `ablation-overlap-seeds -- --train` adds43/44; `ablation-crop-seeds -- --train` adds43/44 to the original detector crop pair. Parent completed artifacts are required. All are validation analyses, not a basis to promote the most favorable seed on the test set. Setup never starts them automatically.

## 8. Demo preparation

The easiest way to use the exact reported demo is the private importer. To rebuild its library instead, complete main generation, model/geometry evaluation, rejection/claim thresholds and detector scores, then run `python demo/catalog.py`. It exports all successful test chimeras, source/reference copies and display aliases. The generation of preparation notes does not expose success counters in the current UI.

`python tools/launch_demo.py --open` starts the local server. Live query scores are request-local and do not overwrite benchmark matrices. New query matching uses the fixed gallery; no new identity enrollment is implemented. Cropping the display copies of authentic images is separate from the untouched scientific dataset.

## Validation performed for this release

Data-free mathematical tests, compilation and isolated import checks, release file hashes and public-content checks are recorded in the release metadata. No new training, full matcher benchmark, pretrained model download or external-database evaluation was run for packaging. Supplying private assets is necessary for those paths, and their runtime success is not inferred from import success alone.
