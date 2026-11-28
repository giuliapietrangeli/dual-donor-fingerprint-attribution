# External sources and attribution

| Component | Origin | Use in this repository | Redistribution |
|---|---|---|---|
| Ferrara, Cappelli & Maltoni, 2017 | https://doi.org/10.1109/TIFS.2016.2639345 | Our image-level adaptation, not official code: MINDTCT and spectral frequency substitutes, finite alignment search | Our adaptation only; no paper PDF |
| NBIS / MINDTCT / BOZORTH3 | https://www.nist.gov/services-resources/software/nist-biometric-image-software-nbis | Minutia extraction and geometric baseline | Obtain/build separately; preserve NIST terms |
| MCC descriptor/matcher | Cappelli et al. 2010, https://doi.org/10.1109/TPAMI.2010.52 | Our regional/pair pipeline calls afis1.2.5 implementation | afis package/wheel is not bundled; https://pypi.org/project/afis/1.2.5/ |
| ResNet / PyTorch / torchvision | https://pytorch.org/vision/stable/models/resnet.html | Standard backbones; task-specific heads/losses and training in project | Install packages separately; preserve their licenses |
| DMD++ | https://github.com/Yu-Yy/DMD , commit feb0ad40e5f340caebb457237d7ef21d5d5724e6 | Regional descriptor/matching adapter, SciPy assignment adaptation | Code and weights not bundled |
| AFR-Net reproduction distributed with JIPNet | https://github.com/XiongjunGuan/JIPNet , commit40d8445c5b3afa55b409ae3221377e54e3ace53f | Adapter to reproduction, not an official AFR-Net reimplementation claim | Code and weights not bundled; JIPNet pair matcher is not a reported final model |
| FVC2002 DB1_A / FVC2000 DB2_A, DB4_A | Dataset publishers | Main and external biometric samples | No dataset images, minutiae or embeddings included; obtain lawful access |

RRF, score normalization, logistic fusion, ROC/DET/EER and ResNet architectures are established methods, not claimed as inventions. Project-specific contributions include regional evidence search, unordered dual-donor scoring, task-specific neural supervision, integration/fusion, rejection protocols, diagnostics and demo. See docs/ARCHITECTURE.md.

No BioLab MCC SDK, JIPNet matcher experiment, unavailable GAN morph generator, old fusion generator, dataset images or pretrained checkpoint is shipped.
