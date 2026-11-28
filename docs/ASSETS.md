# Assets that are intentionally not on GitHub

| Asset | Location expected by retained code | How to obtain |
|---|---|---|
| Main raw DB1_A | `data/originals/FVC2002/Dbs/Db1_a/` | Lawful FVC access; use `tools/prepare_inputs.py` |
| External raw data | `data/originals/FVC2000/…` | Lawful FVC2000 DB2_A/DB4_A access; preserve folder layout expected by external script |
| Frozen protocol files | `data/protocol_a_v1/` | Copied from public `configs/protocol_a_v1/` by preparer |
| NBIS programs | `scripts/third_party/nbis/bin/mindtct`, `bozorth3` | Build/install NIST NBIS for your OS; no binaries bundled |
| MCC code archive | `scripts/third_party/mcc/afis-1.2.5-py3-none-macosx_11_0_arm64.whl` | Obtain afis1.2.5 wheel; preparer copies supplied archive under compatibility filename |
| Generated train/validation | `outputs/generation/ferrara_train_validation_v2/` | `tools/generate.py`; original manifest IDs and masks retained |
| Generated test | `outputs/generation/ferrara_test_fvc2002_v2/` | Same generator, frozen test plan |
| Neural identifiers | `outputs/networks/ferrara_v2_continuation/{DualeOverlap,Frammenti}/best.pt` plus run metadata/validation scores | Train on your private data, or privately obtain original artifacts |
| Binary detector | `outputs/detector_crop_v1/crop/best.pt` and `outputs/detector_cnn_v1/best.pt` plus thresholds | Explicit detector training, or original private artifacts |
| Saved geometric/neural scores | Original relative `outputs/` layout | Regenerate or migrate privately; templates/embeddings/scores are biometric derived data and excluded |
| Demo registry/library | `demo/data/`, `demo/test_set/` | Private importer, or run `demo/catalog.py` after generation and evaluations exist |
| DMD++ | `scripts/third_party/pretrained/DMD/weights_DMDpp.pth` and official code | DMD repository linked in THIRD_PARTY.md |
| AFR-Net reproduction | `scripts/third_party/pretrained/JIPNet/ckpts/AFRNet/best.pth`, reproduction code | JIPNet distribution linked in THIRD_PARTY.md; not an official AFR-Net checkpoint claim |

The wheel filename is a compatibility path from the reference machine. MCC code is read as Python source from `afis/algorithms/mcc.py`, not installed/executed as a native macOS wheel. Other afis native modules are not used. Supply the declared1.2.5 version; don't substitute another matching algorithm unnoticed.

Third-party code must be obtained under its own license. Optional Python adapter dependencies can be installed with `pip install -e '.[pretrained]'`; this does not download checkpoints or third-party source repositories. See their official installation instructions and adapt only in a separately documented environment.

## Private migration

`tools/import_private_assets.py` defaults to dry-run. `--apply` copies selected paths beneath this checkout; `--include-datasets` additionally copies raw originals. Public source code is never overwritten. The copy can be large: query caches and training run artifacts are not small. Profiles `evaluation`, `training`, `all` include wider current-path artifacts. Missing directories are listed, not silently manufactured.

Original artifacts contain hashes of the original source code. These are provenance, not hashes of this trimmed release. The importer does not rewrite them. Demo replay/live inference reads frozen scores/configurations; rerunning an original stage with strict frozen-hash checks against an imported run may intentionally refuse the changed source. Use a clean regeneration workspace for new runs; never forge hashes to pass an old protocol check.
