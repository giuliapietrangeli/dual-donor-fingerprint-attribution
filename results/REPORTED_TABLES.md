# Reported tables — frozen report snapshot

Descriptive tables from the maintained Ferrara-v2 report. No new evaluation. Context and denominators: [report](../docs/REPORT.md). No fingerprint images or score matrices are bundled.

## 2. Glossary and examples

| Term | Plain meaning |
|---|---|
| Finger/identity | A dataset class: one finger, not necessarily a different person |
| Acquisition/scan | A different acquisition of the same finger |
| Donor A/B | The two fingers used to generate the chimera |
| Gallery/galleria | Reference fingerprints of enrolled identities |
| Query | The chimera image to analyze |
| Embedding | A numeric representation of an image or region |
| Attention head | An output weighting feature-map positions |
| Score | A similarity score; not necessarily a probability |
| Unordered pair | A+B and B+A are the same identity answer |
| Training | Data used to update neural weights |
| Validation | Dati di sviluppo per checkpoint, fusioni e soglie |
| Test | Data evaluated with fixed choices and no retuning |
| Frozen | Weights/parameters are not retrained during evaluation |

### 3.2 Frozen split

| Split | Fingers | Source acquisitions 1–4 | Active references5–8 | Purpose |
|---|---:|---:|---:|---|
| Training | 60 | 240 | 240 | Generazione e apprendimento |
| Validation | 20 | 80 | 80 | Selezione e calibration |
| Test | 20 | 80 | 79 | Evaluation of frozen choices |

### 3.3 Chimera counts and generation plan

| Split | Tentativi | Generate | Fallimenti | Successo di generazione |
|---|---:|---:|---:|---:|
| Training | 14.160 | 13.550 | 610 | 95,69% |
| Validation | 1.520 | 1.441 | 79 | 94,80% |
| Test | 1.520 | 1.489 | 31 | 97,96% |

### 5.5 Global and regional MCC

| Parameter | Value |
|---|---:|
| Raggio | 70 pixel |
| Celle spaziali `ns` | 16 |
| Celle direzionali `nd` | 6 |
| Deviazione spatial | 28/3 |
| Deviazione direzionale | 2π/9 |
| Vicini minimi | 4 |
| Frazione valida minima | 0,75 |
| Frazione celle di matching minima | 0,60 |
| Sigmoide `psi_mu`, `psi_tau` | 0,005; 400 |
| Codifica binaria | Yes |
| Consolidamento | LSS-R; 5 iterazioni di rilassamento |
| Maximum minutiae per template | 60, selected by quality |
| Assegnazione LSS unica | Yes, option `unique_lss` |

### 6.6 Data augmentation used

| Trasformazione | Range or rule |
|---|---|
| Rotation | Uniform in [−10°, +10°] |
| Translation x/y | Uniform in [−8,+8] pixel after preprocessing to 320 |
| Contrast | Fattore uniform [0,9;1,1] |
| Gamma | Uniform [0,95;1,05] |
| Brightness | Offset uniform [−5,+5] on scale 0–255 |
| Contribution retention | At least95% of each pure donor region |
| Tentativi geometric | Fino a 8; fallback deterministico all'immagine centrata |
| Flip/specchiamenti | No |
| Deformazioni elastiche | No |

### 6.7 Optimization, duration and checkpoints

| Rete | Arresto effettivo | Miglior checkpoint | Validation rank-1 da sola | Criterio |
|---|---:|---:|---:|---|
| DualeOverlap | 17.000 | **12.000** | 480/1.441 = **33,31%** | Exact pair |
| ResNet per frammenti | 22.000 | **17.000** | 437/1.441 = **30,33%** | Exact pair over all eligible cuts |

### 7.4 Comparison of outputs

| Method | Output before ranking | Training nel progetto | Separazione autonoma |
|---|---|---|---|
| DualeOverlap | 2 embedding da 128 dalla chimera whole | Yes, from scratch | Attenzione appresa |
| ResNet per frammenti | 1 embedding da 128 per ciascun lato candidato | Yes, from scratch | Griglia di tagli |
| DMD++ | Local descriptors and geometric correspondences | No | Minutia subsets per candidate cut |
| AFR-Net reproduction | 384 CNN + 384 Transformer per crop | No | Candidate-side crops |
| JIPNet | Score/verifica e alignment pairwise | No | Adattatore preliminare; prova incompleta |

### 8.2 Six fusion families explored on validation

| Famiglia | Formula o funzionamento |
|---|---|
| RRF ponderata | `w/(60+r_geometrico)+(1−w)/(60+r_rete)`; costante **60** |
| Borda ponderata | Combines normalized ranks; in closed set `max(0,(191−r)/190)` |
| Z-score | Standardizes pair scores per query; sums `w z_g +(1−w) z_n` |
| Min-max | Per query porta ogni lista in [0,1] fra minimum e maximum; mean ponderata |
| Selective | Consults neural evidence when the geometric top-pair margin is small; otherwise retains geometric scores |
| Logistic | Logistic regression on four features, validation-fitted with out-of-fold predictions |

### 9.1 Main results, validation-selected configurations

| Method | Validation R1 ↑ | Test R1 ↑ | Test R3 ↑ | Test R5 ↑ | Test R10 ↑ |
|---|---|---|---|---|---|
| NBIS global | 47,26% | 42,44% | 55,94% | 63,94% | 76,23% |
| NBIS regional | 52,95% | 48,89% | 63,47% | 70,38% | 80,79% |
| MCC global | 85,77% | 79,45% | 89,59% | 92,28% | 96,04% |
| MCC regional | 93,34% | 83,41% | 91,34% | 94,09% | 96,64% |
| DualeOverlap | 33,31% | 27,54% | 50,97% | 60,44% | 75,49% |
| ResNet per frammenti | 30,33% | 26,26% | 45,27% | 54,67% | 67,63% |
| DMD++ | 40,11% | 37,81% | 47,28% | 54,47% | 67,43% |
| AFR-Net | 33,52% | 16,25% | 29,42% | 34,99% | 47,88% |
| NBIS global + DualeOverlap | 64,05% | 59,57% | 79,45% | 86,03% | 92,88% |
| NBIS regional + DualeOverlap | 67,80% | 61,52% | 78,04% | 85,43% | 91,94% |
| MCC global + DualeOverlap | 89,87% | 84,55% | 92,55% | 95,43% | 98,25% |
| MCC regional + DualeOverlap | 94,86% | 87,31% | 94,36% | 96,51% | 98,72% |
| NBIS global + ResNet per frammenti | 62,32% | 54,80% | 72,46% | 80,12% | 88,58% |
| NBIS regional + ResNet per frammenti | 67,59% | 58,29% | 73,88% | 79,92% | 86,90% |
| MCC global + ResNet per frammenti | 89,10% | 83,41% | 91,74% | 94,90% | 97,25% |
| MCC regional + ResNet per frammenti | 94,73% | 86,84% | 93,55% | 96,04% | 98,19% |
| MCC global + DMD++ | 89,45% | 83,55% | 91,81% | 93,75% | 96,44% |
| MCC regional + DMD++ | 94,38% | 86,57% | 92,68% | 94,90% | 97,31% |
| MCC regional + AFR-Net | 94,24% | 84,35% | 91,40% | 94,09% | 96,91% |

### 9.2 Selected techniques and weights

| Combination | Validation choice used for the main result |
|---|---|
| NBIS global + DualeOverlap | Selective; margine ≤0.2; network 50% |
| NBIS regional + DualeOverlap | Z-score; geometry 30% / network 70% |
| MCC global + DualeOverlap | Z-score; geometry 80% / network 20% |
| MCC regional + DualeOverlap | Z-score; geometry 55% / network 45% |
| NBIS global + ResNet per frammenti | Selective; margine ≤0.2; network 50% |
| NBIS regional + ResNet per frammenti | Selective; margine ≤0.3; network 75% |
| MCC global + ResNet per frammenti | Min-max; geometry 80% / network 20% |
| MCC regional + ResNet per frammenti | Min-max; geometry 65% / network 35% |
| MCC global + DMD++ | Min-max; geometry 85% / network 15% |
| MCC regional + DMD++ | Z-score; geometry 65% / network 35% |
| MCC regional + AFR-Net | Z-score; geometry 55% / network 45% |

### 10.1 Five rounds, four withheld fingers per round

| Split | Query×turno | Neither donor enrolled | One donor enrolled | Both enrolled |
|---|---:|---:|---:|---:|
| Validation | 7.205 | 227 | 2.428 | 4.550 |
| Test | 7.445 | 237 | 2.504 | 4.704 |

### 10.4 Test results, main5% profile

| Method | Neither-enrolled FPIR ↓ | Exact-one enrolled ↑ | Exact-two enrolled ↑ |
|---|---|---|---|
| NBIS global | 4,64% | 40,54% | 25,49% |
| NBIS regional | 2,95% | 39,30% | 19,60% |
| MCC global | 1,69% | 64,86% | 44,52% |
| MCC regional | 20,25% | 70,85% | 68,64% |
| DualeOverlap | 3,38% | 11,66% | 1,32% |
| ResNet per frammenti | 7,59% | 16,13% | 2,93% |
| DMD++ | 14,35% | 44,53% | 23,32% |
| AFR-Net | 13,92% | 17,41% | 3,42% |
| NBIS global + DualeOverlap | 4,64% | 46,81% | 25,74% |
| NBIS regional + DualeOverlap | 2,11% | 41,53% | 20,64% |
| MCC global + DualeOverlap | 0,84% | 65,14% | 50,04% |
| MCC regional + DualeOverlap | 17,72% | 73,76% | 72,47% |
| NBIS global + ResNet per frammenti | 4,64% | 46,92% | 25,79% |
| NBIS regional + ResNet per frammenti | 4,22% | 40,50% | 21,30% |
| MCC global + ResNet per frammenti | 0,42% | 61,70% | 47,70% |
| MCC regional + ResNet per frammenti | 13,08% | 71,96% | 69,35% |
| MCC regional + DMD++ | 18,99% | 71,45% | 68,86% |
| MCC global + AFR-Net | 4,64% | 62,38% | 54,78% |
| MCC regional + AFR-Net | 18,99% | 62,34% | 73,02% |

### 10.5 Frozen open-set configurations

| Method | Selected ranking | Rejection support | Validation threshold, profile 5% |
|---|---|---|---|
| NBIS global | Standalone method | raw | 31 |
| NBIS regional | Standalone method | raw | 43 |
| MCC global | Standalone method | raw | 0,028221 |
| MCC regional | Standalone method | raw | 0,0451597 |
| DualeOverlap | Standalone method | raw | 0,81438 |
| ResNet per frammenti | Standalone method | raw | 0,892022 |
| DMD++ | Standalone method | raw | 0,287426 |
| AFR-Net | Standalone method | raw | 0,676132 |
| NBIS global + DualeOverlap | Z-score; geometry 90% / network 10% | raw_geometry | 31 |
| NBIS regional + DualeOverlap | Min-max; geometry 60% / network 40% | raw_geometry | 42 |
| MCC global + DualeOverlap | Selective; margine ≤0.1; network 75% | raw_geometry | 0,0263744 |
| MCC regional + DualeOverlap | Z-score; geometry 40% / network 60% | raw_geometry | 0,0431948 |
| NBIS global + ResNet per frammenti | Z-score; geometry 85% / network 15% | raw_geometry | 31 |
| NBIS regional + ResNet per frammenti | Z-score; geometry 30% / network 70% | raw_geometry | 41 |
| MCC global + ResNet per frammenti | Selective; margine ≤0.05; network 75% | raw_geometry | 0,0273739 |
| MCC regional + ResNet per frammenti | Z-score; geometry 35% / network 65% | raw_geometry | 0,0447579 |
| MCC regional + DMD++ | Z-score; geometry 70% / network 30% | raw_geometry | 0,0451597 |
| MCC global + AFR-Net | Selective; margine ≤0.1; network 75% | raw_geometry | 0,0234846 |
| MCC regional + AFR-Net | Selective; margine ≤0.1; network 75% | raw_geometry | 0,0408991 |

### 11.1 Shared operations and differences

| Scenario | Domanda | Evaluation unit |
|---|---|---|
| 1. Dito singolo registrato, chimera presentata | Is the chimera accepted for declared identity A? | One identity claim |
| 2. Enroll chimera, present individual fingerprints | Would genuine A and B match the mixed reference? | Two identity claims, including joint success |
| 3. Declared pair A+B | Does the chimera belong to this declared pair? | One pair claim |

### 11.3 Calibration of the first two verification scenarios

| Count | Validation | Test |
|---|---:|---:|
| Chimeras | 1.441 | 1.489 |
| Both donor claims | 2.882 | 2.978 |
| Claims for the other18 fingers | 25.938 | 26.802 |

### 11.4 Scenario1 — Enroll a finger, present the chimera

| Method | Accepted donors TAR ↑ | Rejected donors FNMR ↓ | Outsiders accepted FMR ↓ |
|---|---|---|---|
| NBIS global | 56,18% | 43,82% | 1,18% |
| NBIS regional | 50,03% | 49,97% | 0,88% |
| MCC global | 80,96% | 19,04% | 0,71% |
| MCC regional | 86,70% | 13,30% | 3,31% |
| DualeOverlap | 23,74% | 76,26% | 1,09% |
| ResNet per frammenti | 26,93% | 73,07% | 1,18% |
| DMD++ | 52,85% | 47,15% | 2,97% |
| AFR-Net | 24,78% | 75,22% | 1,54% |
| NBIS global + DualeOverlap | 9,34% | 90,66% | 0,80% |
| NBIS regional + DualeOverlap | 62,09% | 37,91% | 1,37% |
| MCC global + DualeOverlap | 89,72% | 10,28% | 1,76% |
| MCC regional + DualeOverlap | 89,86% | 10,14% | 1,93% |
| NBIS global + ResNet per frammenti | 9,34% | 90,66% | 0,80% |
| NBIS regional + ResNet per frammenti | 16,59% | 83,41% | 0,52% |
| MCC global + ResNet per frammenti | 86,27% | 13,73% | 2,77% |
| MCC regional + ResNet per frammenti | 88,45% | 11,55% | 3,22% |
| MCC global + DMD++ | 85,16% | 14,84% | 2,91% |
| MCC regional + DMD++ | 89,96% | 10,04% | 2,34% |
| MCC global + AFR-Net | 84,15% | 15,85% | 2,94% |
| MCC regional + AFR-Net | 83,11% | 16,89% | 2,80% |

### 11.5 Scenario2 — Enroll the chimera, present donor fingerprints

| Method | Both accepted ↑ | Only one accepted | Neither accepted | Outsiders accepted ↓ |
|---|---|---|---|---|
| NBIS global | 31,56% | 49,23% | 19,21% | 1,18% |
| NBIS regional | 27,67% | 44,73% | 27,60% | 0,88% |
| MCC global | 67,29% | 27,33% | 5,37% | 0,71% |
| MCC regional | 75,76% | 21,89% | 2,35% | 3,31% |
| DualeOverlap | 5,78% | 35,93% | 58,29% | 1,09% |
| ResNet per frammenti | 6,38% | 41,10% | 52,52% | 1,18% |
| DMD++ | 26,66% | 52,38% | 20,95% | 2,97% |
| AFR-Net | 4,84% | 39,89% | 55,27% | 1,54% |
| NBIS global + DualeOverlap | 9,34% | 0,00% | 90,66% | 0,80% |
| NBIS regional + DualeOverlap | 32,37% | 59,44% | 8,19% | 1,37% |
| MCC global + DualeOverlap | 79,58% | 20,28% | 0,13% | 1,76% |
| MCC regional + DualeOverlap | 80,32% | 19,07% | 0,60% | 1,93% |
| NBIS global + ResNet per frammenti | 9,34% | 0,00% | 90,66% | 0,80% |
| NBIS regional + ResNet per frammenti | 16,05% | 1,07% | 82,87% | 0,52% |
| MCC global + ResNet per frammenti | 72,53% | 27,47% | 0,00% | 2,77% |
| MCC regional + ResNet per frammenti | 77,03% | 22,83% | 0,13% | 3,22% |
| MCC global + DMD++ | 70,32% | 29,68% | 0,00% | 2,91% |
| MCC regional + DMD++ | 80,32% | 19,27% | 0,40% | 2,34% |
| MCC global + AFR-Net | 68,30% | 31,70% | 0,00% | 2,94% |
| MCC regional + AFR-Net | 66,69% | 32,84% | 0,47% | 2,80% |

### 11.6 Scenario3 — Verify declared pair A+B

| Count | Validation | Test |
|---|---:|---:|
| Claim veri | 1.441 | 1.489 |
| Claim falsi complessivi | 272.349 | 281.421 |
| Incorrect pairs sharing one donor | 51.876 | 53.604 |
| Incorrect pairs sharing no donor | 220.473 | 227.817 |

### 11.6 Scenario3 — Verify declared pair A+B

| Method | EER validation ↓ | EER test ↓ | FMR test at threshold validation ↓ | FNMR test at threshold validation ↓ | EER test, one shared donor ↓ |
|---|---|---|---|---|---|
| NBIS global | 12,22% | 14,92% | 12,16% | 18,47% | 33,91% |
| NBIS regional | 16,67% | 19,63% | 13,51% | 24,85% | 29,94% |
| MCC global | 10,48% | 11,16% | 7,60% | 21,22% | 29,95% |
| MCC regional | 3,96% | 5,64% | 3,68% | 8,46% | 11,55% |
| DualeOverlap | 14,71% | 14,51% | 14,70% | 14,44% | 23,51% |
| ResNet per frammenti | 12,37% | 16,79% | 11,75% | 22,83% | 26,12% |
| DMD++ | 13,60% | 19,07% | 18,12% | 19,41% | 35,73% |
| AFR-Net | 15,48% | 21,16% | 15,20% | 28,54% | 34,92% |
| NBIS global + DualeOverlap | 15,84% | 12,76% | 11,18% | 20,75% | 19,68% |
| NBIS regional + DualeOverlap | 5,84% | 6,70% | 5,68% | 7,86% | 13,92% |
| MCC global + DualeOverlap | 2,22% | 3,83% | 1,98% | 5,44% | 6,58% |
| MCC regional + DualeOverlap | 1,54% | 2,56% | 1,69% | 3,76% | 5,22% |
| NBIS global + ResNet per frammenti | 15,84% | 13,57% | 11,24% | 25,12% | 21,89% |
| NBIS regional + ResNet per frammenti | 23,80% | 19,46% | 17,95% | 32,91% | 24,11% |
| MCC global + ResNet per frammenti | 1,88% | 3,09% | 1,86% | 4,90% | 6,04% |
| MCC regional + ResNet per frammenti | 0,82% | 1,80% | 1,52% | 2,35% | 3,95% |
| MCC global + DMD++ | 2,01% | 3,17% | 2,12% | 4,23% | 6,13% |
| MCC regional + DMD++ | 1,73% | 3,43% | 2,00% | 4,84% | 6,06% |
| MCC global + AFR-Net | 2,01% | 3,63% | 1,76% | 5,57% | 6,98% |
| MCC regional + AFR-Net | 1,73% | 3,69% | 1,77% | 5,84% | 6,92% |

### 12.2 External components and project contributionsons

| Component | Provenienza | Lavoro del progetto |
|---|---|---|
| Database original | FVC2002 | Manifests, finger-disjoint split, checks and protocol |
| Concetto e approccio image-level di chimera | Ferrara et al. 2017 | Adapted implementation, annotations and generation on fixed groups |
| MINDTCT minutia extraction and BOZORTH3 matching | NIST NBIS | Integration into project protocols |
| Algoritmo MCC | Cappelli, Ferrara, Maltoni 2010 | Integrazione dell'implementazione afis e adattatore coordinate |
| MCC implementation used | Ashok Pant, afis 1.2.5 | Regional search, pair scores and evaluation |
| ResNet-18 | Architettura nota | DualeOverlap, percorso frammenti, loss, campionamento, augmentation e training sul task |
| DMD++ e AFR-Net | External models; AFR-Net is a reproduction | Adattatori regionali, cache, fusioni e evaluation |
| RRF/Borda/normalizzazioni/logistica | Tecniche note | Grids, selection, checks and integration |
| Multi-donor protocol | Project-implemented procedure | Pair ranking and rejection with zero/one/two enrolled donors |
| Binary detector ML/CNN | Classificatori e componenti CNN noti | Features, paired monodonor controls, image pipeline, training, protected crops and evaluations |

### 13.2 Essential files

| Percorso relativo a `progetto_fvc` | Contenuto |
|---|---|
| `data/protocol_a_v1/` | Split, images, references, duplicate exclusion and pair plan |
| `scripts/generation/ferrara_image_v2.py` | Generatore attivo |
| `scripts/generation/generate_ferrara_train_validation.py` | Generazione e annotazioni training/validation |
| `outputs/generation/ferrara_train_validation_v2/` | 13.550 training e 1.441 validation; manifesti e annotazioni |
| `outputs/generation/ferrara_test_fvc2002_v2/` | 1.489 chimeras test e manifesti |
| `scripts/generation/regional_hypotheses.py` | 36 hypotheses, eligibility and cut geometry |
| `scripts/evaluation/mcc_matching.py` | Adattatore afis/MCC e score geometric |
| `scripts/networks/ferrara_training_v2.py` | Training from scratch sui data attivi |
| `scripts/networks/continue_ferrara_training.py` | Ripresa, blocchi e early stopping |
| `outputs/networks/ferrara_v2/` | Fase iniziale del training e piano |
| `outputs/networks/ferrara_v2_continuation/completed.json` | Migliori checkpoint e arresti effettivi |
| `outputs/networks/ferrara_v2_continuation/DualeOverlap/best.pt` | Weights selected a 12.000 aggiornamenti |
| `outputs/networks/ferrara_v2_continuation/Frammenti/best.pt` | Weights selected a 17.000 aggiornamenti |
| `scripts/evaluation/ferrara_network_fusion.py` | Benchmark closed set e griglie fusioni |
| `outputs/ferrara_network_closed_set_v1/` | Scores, validation choices and test results of task-trained networks |
| `scripts/pretrained/` | Adattatori DMD++/AFR-Net, fusioni e verifiche |
| `scripts/third_party/pretrained/` | Codice e pesi third_party conservati separatemente |
| `outputs/pretrained_validation_v1/` | Pretrained validation and all fusion selections |
| `outputs/pretrained_test_v1/` | Frozen closed-set candidate tests |
| `scripts/open_set/ferrara_validation.py` / `ferrara_test.py` | Open-set calibration/test for task-trained networks |
| `outputs/open_set_ferrara_validation_v2/` / `open_set_ferrara_test_v1/` | Configurazioni e metriche open set |
| `outputs/open_set_pretrained_validation_v1/` / `open_set_pretrained_test_v1/` | Open set pretrained |
| `scripts/evaluation/ferrara_network_verification.py` | Three verification scenarios with task-trained networks |
| `scripts/pretrained/verification.py` | Three scenarios with pretrained models |
| `outputs/ferrara_network_verification_v1/` / `pretrained_verification_v1/` | Soglie validation, risultati, ROC e DET |

### 14.2 Related work and task correspondence

| Reference | Objective | Relation to this project |
|---|---|---|
| Cappelli, Ferrara, Maltoni 2010, MCC | Ordinary minutia matching | Underlying method, not pair attribution |
| Othman e Ross 2011 | Create and recognize virtual identities | Mixes fingerprints, but does not recover both donors |
| Ferrara et al. 2017 | Generate double identities accepted by matchers | Related to donor verification, different from pair identification |
| Makrushin et al. 2021 | GAN morphing and success on known donors | Identity retention/attack, not pair search |
| Bhattacharya e Puhan 2022, SAMAF | Detect double-identity images using attention | Detection reference, not two output IDs |
| Ferrara et al. 2023 | Differential detector using unmatched minutiae | Attack/detection, not pair ranking |
| Prasad et al. 2024 | Minutia/GAN morph generation | MAP metrics, not pair rank |
| Li e Ramachandra 2024 | Morphing di fingerphoto da smartphone | Different attack settings and metrics |
| Chen et al. 2011 | Separare componenti di impronte sovrapposte | Recupero di componenti, fenomeno visivo diverso |
| Hussein et al. 2026, preprint | Ricostruire e identificare componenti sovrapposte | Masked input; component rank, not exact-pair rank |

### 16.1 All validation-selected closed-set combinations

| Combination | Selected family/configuration | Validation R1 ↑ | Main test evaluated |
|---|---|---|---|
| NBIS global + DualeOverlap | Selective; margine ≤0.2; network 50% | 64,05% | Yes |
| NBIS regional + DualeOverlap | Z-score; geometry 30% / network 70% | 67,80% | Yes |
| MCC global + DualeOverlap | Z-score; geometry 80% / network 20% | 89,87% | Yes |
| MCC regional + DualeOverlap | Z-score; geometry 55% / network 45% | 94,86% | Yes |
| NBIS global + ResNet per frammenti | Selective; margine ≤0.2; network 50% | 62,32% | Yes |
| NBIS regional + ResNet per frammenti | Selective; margine ≤0.3; network 75% | 67,59% | Yes |
| MCC global + ResNet per frammenti | Min-max; geometry 80% / network 20% | 89,10% | Yes |
| MCC regional + ResNet per frammenti | Min-max; geometry 65% / network 35% | 94,73% | Yes |
| NBIS global + DMD++ | Min-max; geometry 55% / network 45% | 52,67% | No |
| NBIS regional + DMD++ | Min-max; geometry 50% / network 50% | 55,79% | No |
| MCC global + DMD++ | Min-max; geometry 85% / network 15% | 89,45% | Yes |
| MCC regional + DMD++ | Z-score; geometry 65% / network 35% | 94,38% | Yes |
| NBIS global + AFR-Net | Min-max; geometry 65% / network 35% | 62,87% | No |
| NBIS regional + AFR-Net | Z-score; geometry 45% / network 55% | 63,71% | No |
| MCC global + AFR-Net | Min-max; geometry 85% / network 15% | 89,04% | No |
| MCC regional + AFR-Net | Z-score; geometry 55% / network 45% | 94,24% | Yes |

### 16.2 Closed-set fusion families with task-trained networks

| Combination | Famiglia/configurazione | Validation R1 ↑ | Test R1 ↑ |
|---|---|---|---|
| NBIS global + DualeOverlap | RRF; geometry 75% / network 25% | 54,41% | 52,65% |
| NBIS global + DualeOverlap | Borda; geometry 70% / network 30% | 53,92% | 51,85% |
| NBIS global + DualeOverlap | Z-score; geometry 50% / network 50% | 63,78% | 59,50% |
| NBIS global + DualeOverlap | Min-max; geometry 45% / network 55% | 63,15% | 58,76% |
| NBIS global + DualeOverlap | ★ Selective; margine ≤0.2; network 50% | 64,05% | 59,57% |
| NBIS global + DualeOverlap | Logistic | 61,42% | 58,43% |
| NBIS regional + DualeOverlap | RRF; geometry 75% / network 25% | 59,54% | 55,67% |
| NBIS regional + DualeOverlap | Borda; geometry 85% / network 15% | 58,02% | 56,21% |
| NBIS regional + DualeOverlap | ★ Z-score; geometry 30% / network 70% | 67,80% | 61,52% |
| NBIS regional + DualeOverlap | Min-max; geometry 40% / network 60% | 66,69% | 61,11% |
| NBIS regional + DualeOverlap | Selective; margine ≤0.2; network 75% | 67,59% | 60,51% |
| NBIS regional + DualeOverlap | Logistic | 65,51% | 61,58% |
| MCC global + DualeOverlap | RRF; geometry 95% / network 5% | 86,95% | 81,93% |
| MCC global + DualeOverlap | Borda; geometry 95% / network 5% | 86,33% | 81,87% |
| MCC global + DualeOverlap | ★ Z-score; geometry 80% / network 20% | 89,87% | 84,55% |
| MCC global + DualeOverlap | Min-max; geometry 80% / network 20% | 89,59% | 84,69% |
| MCC global + DualeOverlap | Selective; margine ≤0.1; network 25% | 89,52% | 84,62% |
| MCC global + DualeOverlap | Logistic | 88,90% | 84,62% |
| MCC regional + DualeOverlap | RRF; geometry 100% / network 0% | 93,34% | 83,41% |
| MCC regional + DualeOverlap | Borda; geometry 100% / network 0% | 93,34% | 83,41% |
| MCC regional + DualeOverlap | ★ Z-score; geometry 55% / network 45% | 94,86% | 87,31% |
| MCC regional + DualeOverlap | Min-max; geometry 55% / network 45% | 94,86% | 87,91% |
| MCC regional + DualeOverlap | Selective; margine ≤0.2; network 50% | 94,86% | 87,64% |
| MCC regional + DualeOverlap | Logistic | 94,10% | 86,17% |
| NBIS global + ResNet per frammenti | RRF; geometry 75% / network 25% | 56,77% | 48,02% |
| NBIS global + ResNet per frammenti | Borda; geometry 85% / network 15% | 55,93% | 48,15% |
| NBIS global + ResNet per frammenti | Z-score; geometry 50% / network 50% | 62,18% | 54,73% |
| NBIS global + ResNet per frammenti | Min-max; geometry 50% / network 50% | 62,25% | 54,33% |
| NBIS global + ResNet per frammenti | ★ Selective; margine ≤0.2; network 50% | 62,32% | 54,80% |
| NBIS global + ResNet per frammenti | Logistic | 60,31% | 52,99% |
| NBIS regional + ResNet per frammenti | RRF; geometry 80% / network 20% | 59,75% | 55,61% |
| NBIS regional + ResNet per frammenti | Borda; geometry 85% / network 15% | 59,20% | 55,27% |
| NBIS regional + ResNet per frammenti | Z-score; geometry 25% / network 75% | 67,45% | 57,89% |
| NBIS regional + ResNet per frammenti | Min-max; geometry 35% / network 65% | 66,90% | 58,83% |
| NBIS regional + ResNet per frammenti | ★ Selective; margine ≤0.3; network 75% | 67,59% | 58,29% |
| NBIS regional + ResNet per frammenti | Logistic | 65,44% | 61,05% |
| MCC global + ResNet per frammenti | RRF; geometry 95% / network 5% | 87,58% | 81,33% |
| MCC global + ResNet per frammenti | Borda; geometry 95% / network 5% | 87,23% | 79,25% |
| MCC global + ResNet per frammenti | Z-score; geometry 80% / network 20% | 89,04% | 83,68% |
| MCC global + ResNet per frammenti | ★ Min-max; geometry 80% / network 20% | 89,10% | 83,41% |
| MCC global + ResNet per frammenti | Selective; margine ≤0.05; network 25% | 88,55% | 83,68% |
| MCC global + ResNet per frammenti | Logistic | 87,51% | 83,61% |
| MCC regional + ResNet per frammenti | RRF; geometry 95% / network 5% | 93,41% | 83,81% |
| MCC regional + ResNet per frammenti | Borda; geometry 100% / network 0% | 93,34% | 83,41% |
| MCC regional + ResNet per frammenti | Z-score; geometry 65% / network 35% | 94,59% | 86,30% |
| MCC regional + ResNet per frammenti | ★ Min-max; geometry 65% / network 35% | 94,73% | 86,84% |
| MCC regional + ResNet per frammenti | Selective; margine ≤0.2; network 50% | 94,59% | 87,91% |
| MCC regional + ResNet per frammenti | Logistic | 94,52% | 86,77% |

### 16.3 Validation fusion families with pretrained models

| Combination | Famiglia/configurazione | Validation R1 ↑ |
|---|---|---|
| NBIS global + DMD++ | RRF; geometry 80% / network 20% | 49,76% |
| NBIS global + DMD++ | Borda; geometry 95% / network 5% | 49,62% |
| NBIS global + DMD++ | Z-score; geometry 55% / network 45% | 52,53% |
| NBIS global + DMD++ | ★ Min-max; geometry 55% / network 45% | 52,67% |
| NBIS global + DMD++ | Selective; margine ≤0.2; network 50% | 52,53% |
| NBIS global + DMD++ | Logistic | 51,77% |
| NBIS regional + DMD++ | RRF; geometry 90% / network 10% | 54,13% |
| NBIS regional + DMD++ | Borda; geometry 95% / network 5% | 54,34% |
| NBIS regional + DMD++ | Z-score; geometry 40% / network 60% | 55,66% |
| NBIS regional + DMD++ | ★ Min-max; geometry 50% / network 50% | 55,79% |
| NBIS regional + DMD++ | Selective; margine ≤0.3; network 50% | 55,31% |
| NBIS regional + DMD++ | Logistic | 54,61% |
| MCC global + DMD++ | RRF; geometry 95% / network 5% | 87,72% |
| MCC global + DMD++ | Borda; geometry 95% / network 5% | 85,98% |
| MCC global + DMD++ | Z-score; geometry 80% / network 20% | 89,38% |
| MCC global + DMD++ | ★ Min-max; geometry 85% / network 15% | 89,45% |
| MCC global + DMD++ | Selective; margine ≤0.1; network 25% | 89,04% |
| MCC global + DMD++ | Logistic | 89,04% |
| MCC regional + DMD++ | RRF; geometry 100% / network 0% | 93,34% |
| MCC regional + DMD++ | Borda; geometry 100% / network 0% | 93,34% |
| MCC regional + DMD++ | ★ Z-score; geometry 65% / network 35% | 94,38% |
| MCC regional + DMD++ | Min-max; geometry 75% / network 25% | 94,38% |
| MCC regional + DMD++ | Selective; margine ≤0.1; network 50% | 94,17% |
| MCC regional + DMD++ | Logistic | 93,89% |
| NBIS global + AFR-Net | RRF; geometry 70% / network 30% | 54,96% |
| NBIS global + AFR-Net | Borda; geometry 65% / network 35% | 54,41% |
| NBIS global + AFR-Net | Z-score; geometry 65% / network 35% | 62,60% |
| NBIS global + AFR-Net | ★ Min-max; geometry 65% / network 35% | 62,87% |
| NBIS global + AFR-Net | Selective; margine ≤0.1; network 50% | 62,60% |
| NBIS global + AFR-Net | Logistic | 57,60% |
| NBIS regional + AFR-Net | RRF; geometry 85% / network 15% | 57,04% |
| NBIS regional + AFR-Net | Borda; geometry 95% / network 5% | 56,14% |
| NBIS regional + AFR-Net | ★ Z-score; geometry 45% / network 55% | 63,71% |
| NBIS regional + AFR-Net | Min-max; geometry 50% / network 50% | 63,15% |
| NBIS regional + AFR-Net | Selective; margine ≤0.3; network 50% | 63,64% |
| NBIS regional + AFR-Net | Logistic | 62,18% |
| MCC global + AFR-Net | RRF; geometry 95% / network 5% | 86,19% |
| MCC global + AFR-Net | Borda; geometry 100% / network 0% | 85,77% |
| MCC global + AFR-Net | Z-score; geometry 90% / network 10% | 88,62% |
| MCC global + AFR-Net | ★ Min-max; geometry 85% / network 15% | 89,04% |
| MCC global + AFR-Net | Selective; margine ≤0.05; network 10% | 88,62% |
| MCC global + AFR-Net | Logistic | 87,79% |
| MCC regional + AFR-Net | RRF; geometry 100% / network 0% | 93,34% |
| MCC regional + AFR-Net | Borda; geometry 100% / network 0% | 93,34% |
| MCC regional + AFR-Net | ★ Z-score; geometry 55% / network 45% | 94,24% |
| MCC regional + AFR-Net | Min-max; geometry 65% / network 35% | 94,10% |
| MCC regional + AFR-Net | Selective; margine ≤0.1; network 50% | 94,10% |
| MCC regional + AFR-Net | Logistic | 93,82% |

### 16.4 Open set: validation of methods promoted to test,5% profile

| Method | Validation FPIR zero ↓ | Validation exact-one ↑ | Validation exact-two ↑ |
|---|---|---|---|
| NBIS global | 3,96% | 46,58% | 30,44% |
| NBIS regional | 4,41% | 45,80% | 24,35% |
| MCC global | 4,85% | 73,93% | 57,16% |
| MCC regional | 4,85% | 82,25% | 75,56% |
| DualeOverlap | 4,85% | 15,12% | 2,31% |
| ResNet per frammenti | 4,85% | 16,14% | 2,44% |
| DMD++ | 4,85% | 51,57% | 25,58% |
| AFR-Net | 4,85% | 23,39% | 6,09% |
| NBIS global + DualeOverlap | 4,85% | 53,29% | 30,51% |
| NBIS regional + DualeOverlap | 4,85% | 47,65% | 25,10% |
| MCC global + DualeOverlap | 4,85% | 73,27% | 62,24% |
| MCC regional + DualeOverlap | 4,85% | 82,91% | 78,29% |
| NBIS global + ResNet per frammenti | 4,85% | 53,25% | 30,51% |
| NBIS regional + ResNet per frammenti | 4,85% | 47,45% | 25,96% |
| MCC global + ResNet per frammenti | 4,85% | 72,53% | 60,55% |
| MCC regional + ResNet per frammenti | 4,85% | 83,07% | 75,87% |
| MCC regional + DMD++ | 4,85% | 82,58% | 75,80% |
| MCC global + AFR-Net | 4,85% | 73,97% | 66,95% |
| MCC regional + AFR-Net | 4,85% | 75,62% | 81,05% |

#### Nominal validation cap 1%

| Method | Test FPIR zero ↓ | Test exact-one ↑ | Test exact-two ↑ |
|---|---|---|---|
| NBIS global | 2,11% | 38,30% | 20,66% |
| NBIS regional | 0,00% | 29,51% | 11,03% |
| MCC global | 0,84% | 53,59% | 31,12% |
| MCC regional | 8,86% | 68,57% | 52,91% |
| DualeOverlap | 0,00% | 5,15% | 0,06% |
| ResNet per frammenti | 0,84% | 7,67% | 0,60% |
| DMD++ | 6,33% | 44,61% | 19,35% |
| AFR-Net | 4,22% | 10,90% | 0,98% |
| NBIS global + DualeOverlap | 1,69% | 43,69% | 19,41% |
| NBIS regional + DualeOverlap | 0,00% | 30,19% | 11,03% |
| MCC global + DualeOverlap | 0,42% | 57,67% | 38,92% |
| MCC regional + DualeOverlap | 7,59% | 72,48% | 61,78% |
| NBIS global + ResNet per frammenti | 1,69% | 43,73% | 19,45% |
| NBIS regional + ResNet per frammenti | 0,00% | 30,03% | 11,56% |
| MCC global + ResNet per frammenti | 0,42% | 49,72% | 31,44% |
| MCC regional + ResNet per frammenti | 5,06% | 67,73% | 53,21% |
| MCC regional + DMD++ | 8,86% | 68,69% | 52,91% |
| MCC global + AFR-Net | 1,69% | 55,55% | 42,92% |
| MCC regional + AFR-Net | 12,66% | 62,82% | 67,01% |

#### Nominal validation cap 10%

| Method | Test FPIR zero ↓ | Test exact-one ↑ | Test exact-two ↑ |
|---|---|---|---|
| NBIS global | 10,13% | 38,82% | 30,63% |
| NBIS regional | 7,59% | 42,01% | 24,47% |
| MCC global | 5,06% | 70,37% | 55,74% |
| MCC regional | 26,58% | 70,09% | 73,04% |
| DualeOverlap | 8,02% | 17,53% | 3,04% |
| ResNet per frammenti | 9,70% | 19,17% | 4,53% |
| DMD++ | 24,05% | 42,49% | 25,26% |
| AFR-Net | 18,99% | 19,81% | 4,66% |
| NBIS global + DualeOverlap | 8,02% | 46,25% | 29,49% |
| NBIS regional + DualeOverlap | 4,64% | 43,45% | 23,79% |
| MCC global + DualeOverlap | 2,11% | 70,05% | 59,38% |
| MCC regional + DualeOverlap | 21,94% | 72,80% | 76,17% |
| NBIS global + ResNet per frammenti | 8,02% | 46,41% | 29,46% |
| NBIS regional + ResNet per frammenti | 6,75% | 44,01% | 26,70% |
| MCC global + ResNet per frammenti | 3,80% | 67,01% | 61,71% |
| MCC regional + ResNet per frammenti | 19,83% | 71,61% | 75,34% |
| MCC regional + DMD++ | 24,89% | 70,85% | 73,62% |
| MCC global + AFR-Net | 9,28% | 64,66% | 58,25% |
| MCC regional + AFR-Net | 22,78% | 60,94% | 75,00% |

#### Validation outsider cap 0.1%

| Method | Test TAR donatori ↑ | Test both accepted ↑ | Test FMR outsiders ↓ |
|---|---|---|---|
| NBIS global | 45,50% | 20,75% | 0,16% |
| NBIS regional | 34,59% | 13,77% | 0,01% |
| MCC global | 63,30% | 42,18% | 0,05% |
| MCC regional | 68,87% | 48,69% | 0,59% |
| DualeOverlap | 7,76% | 0,27% | 0,04% |
| ResNet per frammenti | 11,69% | 1,14% | 0,19% |
| DMD++ | 46,10% | 19,48% | 0,40% |
| AFR-Net | 10,58% | 0,60% | 0,19% |
| NBIS global + DualeOverlap | 9,17% | 9,07% | 0,09% |
| NBIS regional + DualeOverlap | 41,77% | 9,20% | 0,22% |
| MCC global + DualeOverlap | 69,71% | 41,03% | 0,16% |
| MCC regional + DualeOverlap | 76,26% | 54,67% | 0,33% |
| NBIS global + ResNet per frammenti | 9,17% | 9,07% | 0,09% |
| NBIS regional + ResNet per frammenti | 15,11% | 13,36% | 0,03% |
| MCC global + ResNet per frammenti | 58,26% | 18,47% | 0,21% |
| MCC regional + ResNet per frammenti | 63,83% | 31,23% | 0,46% |
| MCC global + DMD++ | 60,17% | 21,63% | 0,24% |
| MCC regional + DMD++ | 76,90% | 55,07% | 0,37% |
| MCC global + AFR-Net | 59,77% | 20,89% | 0,27% |
| MCC regional + AFR-Net | 71,49% | 45,27% | 0,53% |

#### Validation outsider cap 5%

| Method | Test TAR donatori ↑ | Test both accepted ↑ | Test FMR outsiders ↓ |
|---|---|---|---|
| NBIS global | 66,96% | 44,93% | 5,93% |
| NBIS regional | 60,88% | 39,02% | 4,01% |
| MCC global | 90,63% | 82,94% | 4,94% |
| MCC regional | 92,85% | 86,30% | 9,98% |
| DualeOverlap | 50,74% | 25,65% | 5,43% |
| ResNet per frammenti | 47,11% | 20,15% | 5,45% |
| DMD++ | 59,67% | 35,80% | 10,87% |
| AFR-Net | 41,71% | 13,23% | 5,95% |
| NBIS global + DualeOverlap | 9,34% | 9,34% | 3,54% |
| NBIS regional + DualeOverlap | 77,64% | 57,49% | 5,26% |
| MCC global + DualeOverlap | 95,53% | 91,13% | 7,28% |
| MCC regional + DualeOverlap | 94,56% | 89,25% | 6,88% |
| NBIS global + ResNet per frammenti | 9,34% | 9,34% | 3,54% |
| NBIS regional + ResNet per frammenti | 17,06% | 16,92% | 3,13% |
| MCC global + ResNet per frammenti | 94,86% | 89,72% | 10,93% |
| MCC regional + ResNet per frammenti | 95,37% | 90,73% | 10,07% |
| MCC global + DMD++ | 95,23% | 90,46% | 12,28% |
| MCC regional + DMD++ | 95,84% | 91,74% | 9,56% |
| MCC global + AFR-Net | 93,62% | 87,24% | 11,37% |
| MCC regional + AFR-Net | 89,39% | 79,05% | 8,04% |

### 16.7 Main verification thresholds

| Method | Identity-claim threshold | Pair-claim threshold |
|---|---|---|
| NBIS global | 28 | 45 |
| NBIS regional | 36 | 18,895 |
| MCC global | 0,022528 | 0,0542853 |
| MCC regional | 0,0424278 | 0,033422 |
| DualeOverlap | 0,760922 | 0,893887 |
| ResNet per frammenti | 0,861948 | 1,1782 |
| DMD++ | 0,261319 | 0,341497 |
| AFR-Net | 0,643802 | 0,685413 |
| NBIS global + DualeOverlap | 20 | 2,03266 |
| NBIS regional + DualeOverlap | 1,30407 | 1,36554 |
| MCC global + DualeOverlap | 0,63521 | 2,46408 |
| MCC regional + DualeOverlap | 0,788528 | 1,98792 |
| NBIS global + ResNet per frammenti | 20 | 2,03077 |
| NBIS regional + ResNet per frammenti | 31 | 2,06048 |
| MCC global + ResNet per frammenti | 0,423188 | 0,80817 |
| MCC regional + ResNet per frammenti | 0,486718 | 0,621679 |
| MCC global + DMD++ | 0,358788 | 0,805609 |
| MCC regional + DMD++ | 0,61679 | 2,33491 |
| MCC global + AFR-Net | 0,383851 | 0,808553 |
| MCC regional + AFR-Net | 0,840652 | 2,13241 |

### 16.8 Actual method coverage

| Method | Closed set test | Open set test | Identity claims scenarios 1–2 | Declared pair scenario 3 |
|---|---|---|---|---|
| NBIS global | Yes | Yes | Yes | Yes |
| NBIS regional | Yes | Yes | Yes | Yes |
| MCC global | Yes | Yes | Yes | Yes |
| MCC regional | Yes | Yes | Yes | Yes |
| DualeOverlap | Yes | Yes | Yes | Yes |
| ResNet per frammenti | Yes | Yes | Yes | Yes |
| DMD++ | Yes | Yes | Yes | Yes |
| AFR-Net | Yes | Yes | Yes | Yes |
| NBIS global + DualeOverlap | Yes | Yes | Yes | Yes |
| NBIS regional + DualeOverlap | Yes | Yes | Yes | Yes |
| MCC global + DualeOverlap | Yes | Yes | Yes | Yes |
| MCC regional + DualeOverlap | Yes | Yes | Yes | Yes |
| NBIS global + ResNet per frammenti | Yes | Yes | Yes | Yes |
| NBIS regional + ResNet per frammenti | Yes | Yes | Yes | Yes |
| MCC global + ResNet per frammenti | Yes | Yes | Yes | Yes |
| MCC regional + ResNet per frammenti | Yes | Yes | Yes | Yes |
| NBIS global + DMD++ | Validation only | Validation only | Not evaluated | Not evaluated |
| NBIS regional + DMD++ | Validation only | Validation only | Not evaluated | Not evaluated |
| MCC global + DMD++ | Yes | Validation only | Yes | Yes |
| MCC regional + DMD++ | Yes | Yes | Yes | Yes |
| NBIS global + AFR-Net | Validation only | Validation only | Not evaluated | Not evaluated |
| NBIS regional + AFR-Net | Validation only | Validation only | Not evaluated | Not evaluated |
| MCC global + AFR-Net | Validation only | Yes | Yes | Yes |
| MCC regional + AFR-Net | Yes | Yes | Yes | Yes |

### 16.9 Fingers in frozen groups

| Split | Finger IDs |
|---|---|
| train | 1, 3, 4, 7, 8, 10, 11, 12, 14, 17, 19, 20, 21, 22, 24, 25, 27, 28, 32, 33, 34, 37, 40, 41, 43, 44, 45, 47, 48, 50, 51, 52, 53, 54, 55, 57, 59, 60, 61, 64, 65, 67, 68, 69, 70, 71, 72, 74, 77, 82, 83, 85, 86, 88, 90, 91, 94, 97, 98, 100 |
| validation | 2, 5, 15, 16, 18, 26, 29, 31, 35, 38, 42, 46, 56, 75, 76, 78, 87, 89, 93, 99 |
| test | 6, 9, 13, 23, 30, 36, 39, 49, 58, 62, 63, 66, 73, 79, 80, 81, 84, 92, 95, 96 |

### 16.9 Fingers in frozen groups

| Round | Withheld fingers |
|---|---|
| 1 | 18, 26, 76, 99 |
| 2 | 38, 75, 78, 93 |
| 3 | 29, 42, 56, 89 |
| 4 | 5, 15, 46, 87 |
| 5 | 2, 16, 31, 35 |

### 16.9 Fingers in frozen groups

| Round | Withheld fingers |
|---|---|
| 1 | 30, 36, 80, 96 |
| 2 | 62, 79, 81, 95 |
| 3 | 39, 63, 73, 92 |
| 4 | 9, 13, 66, 84 |
| 5 | 6, 23, 49, 58 |

### 16.11 Retrospective statistical analysis

| Comparison against our fusion | Rank-1 comparator → our fusion ↑ | Recovered / lost | Gain | Approximate bootstrap interval adjusted for two comparisons |
|---|---|---|---|---|
| Contro MCC regional | 83,41% → 87,31% | 67 / 9 | +3,90 punti percentuali | da +1,34 a +6,90 punti |
| Contro MCC regional + DMD++ | 86,57% → 87,31% | 41 / 30 | +0,74 punti percentuali | from −2,00 to +3,59 percentage points |

### 16.12 DualeOverlap attention diagnostics

| Measure | Validation | Test | Significato |
|---|---:|---:|---|
| Overlap mean of attention maps ↓ | 0,0236 | 0,0302 | 0 = separate,1 = identical; shared mass, not pixel overlap percentage |
| Median overlap | 0,0138 | 0,0149 | Median across chimeras |
| 5th–95th overlap percentile | 0,0030–0,0764 | 0,0031–0,1092 | Case dispersion, not a confidence interval |
| Mean effective cells per head | 18,79 su 100 | 18,06 su 100 | Esponenziale dell'entropia: concentrazione spatial |
| Both heads share top identity before pair constraint ↓ | 87/1.441 (6,04%) | 86/1.489 (5,78%) | Final decoder enforces distinct identities |
| Standalone network exact-pair Rank-1 ↑ | 480/1.441 (33,31%) | 410/1.489 (27,54%) | Reproduced from cached decisions; distinct from spatial separation |

### 16.13 Targeted open-set rejection — validation only

| Sistema | Rejection rule | Neither donor enrolled: unknowns accepted ↓ | One donor enrolled: exact response ↑ | Both donors enrolled: exact pair ↑ |
|---|---|---:|---:|---:|
| MCC regional | Solo punteggio | 3,08% | 81,14% | 71,93% |
| MCC regional | Score × margin | 3,08% | 85,50% | 77,14% |
| MCC regional | Margin filter ≥0,05 | 3,08% | 81,51% | 71,74% |
| MCC regional + DualeOverlap | Solo punteggio | 3,08% | 83,11% | 76,11% |
| MCC regional + DualeOverlap | **Score × margin** | **2,64%** | **85,71%** | **78,48%** |
| MCC regional + DualeOverlap | Margin filter ≥0,05 | 3,08% | 83,77% | 75,71% |
| MCC regional + ResNet per frammenti | Solo punteggio | 3,08% | 82,83% | 74,79% |
| MCC regional + ResNet per frammenti | Score × margin | 3,52% | 84,72% | 78,46% |
| MCC regional + ResNet per frammenti | Margin filter ≥0,05 | 3,08% | 83,03% | 74,53% |

### 16.14 Supplementary targeted-rejection test

| Rejection, unchanged ranking | Neither donor enrolled: unknowns accepted ↓ | One donor enrolled: exact response ↑ | Both donors enrolled: exact pair ↑ |
|---|---:|---:|---:|
| Originale, validation calibration al 5% | 42/237 (17,72%) | 1.847/2.504 (73,76%) | 3.409/4.704 (72,47%) |
| Solo punteggio, validation calibration al 3% | 32/237 (13,50%) | 1.848/2.504 (73,80%) | 3.292/4.704 (69,98%) |
| **Score × margin, validation calibration al 3%** | **12/237 (5,06%)** | **1.967/2.504 (78,55%)** | **3.216/4.704 (68,37%)** |

### 16.15 Overlap-penalty ablation — completed on validation

| Measure on validation (1.441 chimeras) | With penalty 0,5 | Without penalty |
|---|---:|---:|
| Miglior checkpoint, aggiornamento | 12.000 | 14.000 |
| Exact pair rank-1 of best checkpoint ↑ | **480/1.441 (33,31%)** | 421/1.441 (29,22%) |
| Overlap mean of best checkpoint ↓ | **0,0236** | 0,0966 |
| Mean mass on assigned pure region of best checkpoint ↑ | **76,95%** | 73,98% |
| Both heads with assigned pure-region mass >0,5 | 1.403/1.441 | 1.383/1.441 |
| Exact pair at step18.000 shared ↑ | **395/1.441 (27,41%)** | 381/1.441 (26,44%) |

#### Geometric pilot results

| Variante | MCC global ↑ | MCC regional ↑ | MCC regional + DualeOverlap ↑ |
|---|---:|---:|---:|
| Originale | 18/20 (90%) | 20/20 (100%) | 20/20 (100%) |
| Angolo off-grid | 18/20 (90%) | 20/20 (100%) | 20/20 (100%) |
| Decentrato | 15/20 (75%) | 16/20 (80%) | 15/20 (75%) |
| Combinato | 14/20 (70%) | 14/20 (70%) | 16/20 (80%) |

#### External authentic-image results

| Method | FVC2000 DB2_A reale | FVC2000 DB4_A sintetico |
|---|---:|---:|
| MCC global | 398/400 (99,50%) | 400/400 (100,00%) |
| NBIS global | 395/400 (98,75%) | 396/400 (99,00%) |
| DualeOverlap encoder global, diagnostico | 316/400 (79,00%) | 337/400 (84,25%) |
| DualeOverlap maximum sulle teste, diagnostico | 227/400 (56,75%) | 229/400 (57,25%) |

#### External closed-set results

| Database | Method | Rank1 ↑ | Rank3 ↑ | Rank5 ↑ |
|---|---|---:|---:|---:|
| FVC2000 DB2_A reale | MCC global | 72,58% | 82,62% | 87,36% |
| FVC2000 DB2_A reale | MCC regional | 77,34% | 86,08% | 89,84% |
| FVC2000 DB2_A reale | MCC regional + DualeOverlap | **79,65%** | **88,48%** | **91,96%** |
| FVC2000 DB2_A reale | DualeOverlap sola | 11,23% | 23,88% | 31,85% |
| FVC2000 DB4_A sintetico | MCC global | 47,02% | 64,02% | 71,39% |
| FVC2000 DB4_A sintetico | MCC regional | 56,23% | 70,37% | 76,90% |
| FVC2000 DB4_A sintetico | MCC regional + DualeOverlap | **59,70%** | **74,14%** | **80,02%** |
| FVC2000 DB4_A sintetico | DualeOverlap sola | 5,90% | 15,40% | 22,48% |

### 16.20 Frozen external open-set evaluation — completed

| Database | Method | Neither donor enrolled: FPIR ↓ | One donor enrolled: exact response ↑ | Both donors enrolled: exact pair ↑ |
|---|---|---:|---:|---:|
| DB2 reale | MCC global | 0,08% | 57,95% | 33,03% |
| DB2 reale | MCC regional | 9,26% | 68,64% | 53,53% |
| DB2 reale | DualeOverlap sola | 11,28% | 4,71% | 0,64% |
| DB2 reale | MCC regional + DualeOverlap | 7,83% | 68,66% | 55,17% |
| DB2 reale | Mix solo punteggio, calibration3% | 6,14% | 68,45% | 53,58% |
| DB2 reale | Mix punteggio × margin, calibration3% | **3,54%** | **71,82%** | **55,73%** |
| DB4 sintetico | MCC global | 3,68% | 42,02% | 19,77% |
| DB4 sintetico | MCC regional | 38,30% | 48,62% | 42,95% |
| DB4 sintetico | DualeOverlap sola | 11,21% | 2,98% | 0,30% |
| DB4 sintetico | MCC regional + DualeOverlap | 33,54% | 48,56% | 43,47% |
| DB4 sintetico | Mix solo punteggio, calibration3% | 28,16% | 49,36% | 41,36% |
| DB4 sintetico | Mix punteggio × margin, calibration3% | **14,26%** | **52,62%** | 35,27% |

### 17.5 ML baseline results — validation only

| Measure | Model creste | Solo geometry, control |
|---|---:|---:|
| AUC authentic images originals vs chimeras ↑ | 0,8331 | 0,8746 |
| AUC controls transformed vs chimeras ↑ | 0,7873 | 0,4745 |
| EER originals vs chimeras ↓ | 24,99% | 21,24% |
| EER controls vs chimeras ↓ | 28,75% | 52,41% |
| Missed chimeras at profile5% ↓ | 1.098/1.441 (76,20%) | 1.383/1.441 (95,98%) |
| Authentic images false alarms ↓ | 2/80 (2,50%) | 0/80 (0%) |
| Controls false alarms ↓ | 144/2.882 (5,00%) | 144/2.882 (5,00%) |

### 17.7 Linear/nonlinear comparison results

| Measure | Linear ridge features | Nonlinear ridge features |
|---|---:|---:|
| AUC originals ↑ | 0,8331 | 0,8351 |
| AUC controls transformed ↑ | 0,7873 | 0,7766 |
| EER originals ↓ | 24,99% | 23,74% |
| EER controls transformed ↓ | 28,75% | 30,88% |
| Chimeras detected at profile5% ↑ | 343/1.441 (23,80%) | 396/1.441 (27,48%) |
| Originals false alarms ↓ | 2/80 (2,50%) | 3/80 (3,75%) |
| Controls false alarms ↓ | 144/2.882 (5,00%) | 144/2.882 (5,00%) |

### 17.9 CNN results — validation only

| Method | Chimeras detected ↑ | Originals false alarms ↓ | Controls false alarms ↓ | EER originals ↓ | EER controls ↓ |
|---|---:|---:|---:|---:|---:|
| ML lineare | 23,80% | 2,50% | 5,00% | 24,99% | 28,75% |
| Nonlinear ML | 27,48% | 3,75% | 5,00% | 23,74% | 30,88% |
| CNN from scratch | **96,53%** | **1,25%** | 5,00% | **2,22%** | **4,37%** |

### 17.10 Frozen detector test — completed

| Model, validation threshold at profile5% | Chimeras detected ↑ | Originals false alarms ↓ | Controls false alarms ↓ | EER originals ↓ | EER controls ↓ |
|---|---:|---:|---:|---:|---:|
| ML lineare | 26,33% | 6,25% | 4,87% | 28,75% | 32,51% |
| Nonlinear ML | 33,71% | 7,50% | 9,54% | 28,65% | 31,97% |
| **CNN from scratch** | **97,04%** | **0,00%** | **1,38%** | **1,26%** | **2,03%** |

### 17.11 Detector-specific leakage audit — completed

| Control | Esito |
|---|---|
| Training/validation/test fingers | 60/20/20, disjoint sets |
| Viste effective di training CNN | 96.000, nessun genitore validation/test |
| Distinct base images used by CNN | 29.337, all from60 training fingers only |
| Chimera/control provenance | Both parents, including footprint/alignment parents, in the same split |
| Cache ML e tre fold training | ID, classi, genitori e conteggi coerenti; fit/evaluation parent-disjoint |
| Initial CNN weights | Match random seed42 initialization, no pretrained weights |
| Best e soglie | Step4000 matches history/validation criterion; all test thresholds equal validation |
| Campioni e classi valutati | Validation/test IDs and labels exactly match manifests |
| Duplicati originals tra split | 0 groups |
| Native image/control cross-split duplicates | 0 groups |
| Duplicati input CNN base tra split | 0 groups |
| Originals, caches, sources and weights | Hashes unchanged;800 originals rechecked at completion |

### 17.13 External detector results

| Database | Chimeras detected ↑ | Originals false alarms ↓ | Controls false alarms ↓ | EER originals ↓ | EER controls ↓ |
|---|---:|---:|---:|---:|---:|
| FVC2002 DB1_A principale, test | 97,04% | 0/80 (0,00%) | 41/2.978 (1,38%) | 1,26% | 2,03% |
| FVC2000 DB2_A reale | 6.173/7.542 (81,85%) | 19/400 (4,75%) | 2.616/15.084 (17,34%) | 9,00% | 17,65% |
| FVC2000 DB4_A sintetico | 5.375/7.012 (76,65%) | 4/400 (1,00%) | 331/14.024 (2,36%) | 7,25% | 8,46% |

### 17.14 External detector error diagnostics

| Risultato | DB2 reale | DB4 sintetico |
|---|---:|---:|
| False alarm control A, crop | 1.198/7.542 (15,88%) | 118/7.012 (1,68%) |
| False alarm control B, alignment+crop | 1.418/7.542 (18,80%) | 213/7.012 (3,04%) |
| Controls false alarms whose original was below threshold | 1.953/2.616 (74,66%) | 305/331 (92,15%) |

### 17.14 External detector error diagnostics

| Real DB2 control quartiles, boundaries from all covariates | Quartile basso: FP | Quartile alto: FP |
|---|---:|---:|
| Contrast locale | 38,40% | 7,58% |
| Area foreground relativa all'original | 26,33% | 8,57% |
| Ridge coherence | 29,67% | 4,85% |

### 17.15 Controlled validation perturbations — completed

| Operazione | Originals: false alarms ↓ | Controls: false alarms ↓ |
|---|---:|---:|
| Baseline | 1,25% | 5,00% |
| Contrast75% | 1,25% | 5,45% |
| Contrast50% | 2,50% | 7,36% |
| Area mantenuta85%, mean4direzioni | 2,50% | 6,19% |
| Area mantenuta70%, mean4direzioni | 4,06% | 5,43% |

### 17.15 Controlled validation perturbations — completed

| Parte eliminata | Controls FP,85% retained | Controls FP,70% retained |
|---|---:|---:|
| Sinistra | 5,14% | 3,40% |
| High | 5,62% | 5,45% |
| Destra | 4,51% | 3,47% |
| Low | 9,51% | 9,40% |

### 17.16 Controlled CNN comparison with/without crop — completed

| Measure validation | Control | Crop |
|---|---:|---:|
| Miglior checkpoint | 4.000 | 3.750 |
| Chimeras detected ↑ | 1.391/1.441 (96,53%) | 1.437/1.441 (99,72%) |
| Authentic images FP ↓ | 1/80 (1,25%) | 2/80 (2,50%) |
| Controls FP ↓ | 144/2.882 (5,00%) | 144/2.882 (5,00%) |
| EER controls ↓ | 4,37% | 1,94% |
| Chimeras detected at step4.000 shared ↑ | 1.391/1.441 (96,53%) | 1.427/1.441 (99,03%) |

### 17.18 Crop CNN: test evaluation completed

| Method | Chimeras detected ↑ | Authentic images FP ↓ | Controls FP ↓ | EER controls ↓ |
|---|---:|---:|---:|---:|
| CNN baseline | 97,04% | 0,00% | 1,38% | 2,03% |
| CNN with crop | 99,46% | 0,00% | 1,04% | 0,69% |

### 17.20 Crop CNN: external results completed

| Database | CNN | Chimeras detected ↑ | Authentic images FP ↓ | Controls FP ↓ | EER controls ↓ |
|---|---|---:|---:|---:|---:|
| DB2 reale | Precedente | 81,85% | 4,75% | 17,34% | 17,65% |
| DB2 reale | Crop | 97,52% | 18,25% | 30,82% | 12,65% |
| DB4 sintetico | Precedente | 76,65% | 1,00% | 2,36% | 8,46% |
| DB4 sintetico | Crop | 98,22% | 10,75% | 15,72% | 5,72% |

### 17.21 External ROC comparison at matched false-alarm budgets

| Database | Tetto FP su ciascuna categoria | Chimeras detected baseline ↑ | Chimeras detected crop ↑ |
|---|---:|---:|---:|
| DB2 reale | 1% | 11,91% | 31,15% |
| DB2 reale | 5% | 43,95% | 68,42% |
| DB2 reale | 10% | 67,78% | 83,08% |
| DB4 sintetico | 1% | 67,91% | 78,65% |
| DB4 sintetico | 5% | 86,00% | 93,43% |
| DB4 sintetico | 10% | 93,17% | 96,93% |

### 18.1 Completed work

| Blocco | Status and result | Sezioni |
|---|---|---|
| Dati e generazione | Finger split60/20/20, sources1–4/gallery5–8; adapted Ferrara v2, failures separate | 3–4 |
| Identificazione closed set | Geometry, task-trained/pretrained networks and validation-selected fusions; regional MCC+DualeOverlap87,31% exact-pair test Rank1 | 5–9,16.1–16.2 |
| Identificazione open set | Zero/one/two enrolled donors, five rounds; test results and threshold profiles. No open-set Rank3/5 defined in the active protocol | 10,16.3–16.6 |
| Rifiuto open set mirato | Validation/test complete: FPIR5,06%, exact-one78,55%, exact-two68,37%; FPIR≤3% test target not met | 16.13–16.14 |
| Tre interpretazioni di verifica | Single-identity, both-donor and declared-pair claims; validation thresholds, ROC/DET/EER. The first two interpretations share numeric comparisons | 11 |
| Statistica | Paired dependence-aware checks; gain over regional MCC, insufficient evidence of superiority over MCC+DMD++ | 16.11 |
| Attenzioni e ablation | Attention diagnostics and equal-budget overlap ablation, three seeds on validation | 16.12,16.15,18.5 |
| Tagli decentrati | Paired80-image validation pilot; limited sensitivity check, not generality to every morphology | 16.16 |
| Database third_party, riconoscimento | Real DB2 and synthetic DB4, five20-finger groups; selected methods, closed/open set without external recalibration | 16.17–16.20 |
| Binary detector | Linear/nonlinear ML, baseline/crop CNN; validation/test and two external datasets, leakage audit | 17 |
| Diagnosi e crop | Validation perturbations, paired training, main-test99,46% detection; external ROC at matched FP budgets, distinct from operating thresholds | 17.14–17.21 |

#### Crop seed-repeat results and interpretation

| Seed | Chimeras detected control ↑ | Chimeras detected crop ↑ | EER controls, control ↓ | EER controls, crop ↓ |
|---|---:|---:|---:|---:|
| 42 | 96,53% | 99,72% | 4,37% | 1,94% |
| 43 | 99,65% | 99,51% | 1,94% | 1,87% |
| 44 | 100,00% | 99,93% | 1,04% | 1,34% |

#### Three-seed overlap results and conclusion

| Seed | With penalty: best rank1 ↑ | Without penalty: best rank1 ↑ | With penalty: final18000 ↑ | Without penalty: final18000 ↑ |
|---|---:|---:|---:|---:|
| 42 | 33,31% (480/1.441) | 29,22% (421/1.441) | 27,41% | 26,44% |
| 43 | 37,34% (538/1.441) | 32,96% (475/1.441) | 37,34% | 30,40% |
| 44 | 31,85% (459/1.441) | 33,45% (482/1.441) | 27,76% | 25,12% |
