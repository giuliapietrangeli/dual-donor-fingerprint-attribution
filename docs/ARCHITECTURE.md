# Architecture, choices and ownership

## What is external

NBIS MINDTCT extracts minutiae; BOZORTH3 compares them. The afis1.2.5 MCC implementation builds/matches cylinder descriptors; it is distinct from the BioLab SDK. ResNet-18 is a torchvision architecture. DMD++ and the AFR-Net reproduction have their own external code/checkpoints and task-specific crop/descriptor assumptions. None is redistributed or claimed as an original invention. Ferrara2017 supplies the generation method being adapted; the project does not claim an exact official implementation.

## What the project implements

1. Frozen finger split, scan separation, duplicate exclusion, ordered generation plan and failure accounting.
2. Image-level Ferrara-v2 adaptation with orientation transport and explicitly declared substitutions, plus generated contribution masks for training/diagnostics only.
3. Source-blind regional hypotheses. MINDTCT is extracted once, retained minutiae are partitioned; inference does not receive the generator's true cut, labels or donor masks.
4. Global/regional pair scores with distinct identities, permutation-invariant assignments and conservative handling of ties.
5. DualeOverlap attention/projection heads, symmetric identity supervision, overlap penalty; fragment recognition training and regional inference.
6. Validation-selected fusion among geometric and neural scores, and open-set rejection rules based on support and relative margin.
7. Three declared-claim interpretations, ROC/DET/EER, exact pair ranking and independent accounting of false identifications/rejections.
8. Separate single-image ML/CNN detector with monodonor controls, diagnostics, crop intervention and paired seed repeats.
9. Evaluation orchestration, external transfer, statistical/attention/off-grid checks and local interactive demo.

“Original code” means code developed to implement/adapt/integrate these steps, not a claim that all component methods are new to the literature. Dataset scarcity, donor dependence, selection on a small validation set, imperfect threshold transfer and sensitivity to generator/sensor artifacts remain explicit limitations.

## Code map

| Area | Maintained implementation |
|---|---|
| Generator | `scripts/generation/ferrara_image_v2.py` and `generate_ferrara_train_validation.py`; portable generator entry `tools/generate.py` |
| Autonomous regions | `scripts/generation/regional_hypotheses.py` |
| Native geometric scores | `scripts/evaluation/ferrara_inference.py`, `mcc_matching.py`, `metodi_nbis.py` |
| Identifier training | `scripts/networks/ferrara_training_v2.py`, `continue_ferrara_training.py` |
| Fusion | `scripts/evaluation/ferrara_network_fusion.py` |
| Open set | `scripts/open_set/ferrara_validation.py`, `ferrara_test.py`, `rifiuto_mirato_*` |
| Verification | `scripts/evaluation/ferrara_network_verification.py` |
| Pretrained adapters | `scripts/pretrained/` and matching open-set adapters |
| Detector | `scripts/detection/` |
| Diagnostics/ablation | `scripts/analysis/`, `scripts/networks/ablation_overlap_*`, `scripts/detection/multiseed_crop.py` |
| Demo | `demo/server.py`, `engine.py`, `live.py`, `web/` |

Support-only modules use English filenames and retain compatible internal symbols. Historical `main` blocks are disabled and unused function/class definitions pruned. Those modules are not advertised as independent experiments, and their unused historical output constants do not mean old result directories are shipped or required by the maintained stage. Source hashes and the import graph provide traceability.

## Known platform boundary

The scientific experiment was performed on Apple MPS. Some original identifier-training/resumption functions explicitly save/restore MPS RNG state and require MPS. The repository exposes this limitation instead of silently changing training semantics. CPU/MPS evaluation and setup are supported by the relevant paths; training on another backend would require a separate validated adaptation. No training was performed to build this release.
