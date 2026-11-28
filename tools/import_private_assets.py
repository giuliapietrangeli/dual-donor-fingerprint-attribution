"""OPTIONAL local migration of private assets; nothing is downloaded or published."""
import argparse,hashlib,json,shutil
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[1]))
from repository_paths import Path
from _bootstrap import ROOT
OUTPUT_DIRS='''chimere/ferrara_train_validation_v2 chimere/ferrara_test_fvc2002_v2 chimere/ferrara_esterne_v1
reti/ferrara_v2_training reti/ferrara_v2_notte reti/ablation_overlap_ferrara_v1 reti/ablation_overlap_multiseed_v1
closed_ferrara_reti_nuove_v1 trasferimento_ferrara_v2 confronto_ferrara_v2 validation_a_v1 test_finale_v1/nbis
open_set_mix_validation_v1 open_set_ferrara_validation_v2 open_set_ferrara_test_v1 open_set_rifiuto_mirato_validation_v1 open_set_rifiuto_mirato_test_v1
verifiche_ferrara_reti_nuove_v1 preaddestrati_validation_v1 preaddestrati_test_v1 open_set_preaddestrati_validation_v1 open_set_preaddestrati_test_v1 verifiche_preaddestrati_v1
statistica_ferrara_v1 attenzioni_ferrara_v1 pilota_offgrid_v1 autentiche_esterne_v1 test_chimere_esterne_v1 open_set_esterne_v1
rilevatore_ml_v1 rilevatore_ml_nonlineare_v1 rilevatore_cnn_v1 rilevatore_test_v1 rilevatore_crop_v1 rilevatore_crop_test_v1 rilevatore_crop_multiseed_v1 rilevatore_esterno_v1 rilevatore_esterno_crop_v1 diagnosi_rilevatore_esterno_v1 perturbazioni_rilevatore_validation_v1 rilevatore_roc_esterno_crop_v1'''.split()
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',type=Path,required=True);p.add_argument('--profile',choices=['demo','evaluation','training','all'],default='demo');p.add_argument('--include-datasets',action='store_true');p.add_argument('--apply',action='store_true',help='Default is dry-run, prints only source paths. Private files remain ignored by git.');a=p.parse_args();source=_NativePath(a.project).resolve()
 if source==ROOT:raise SystemExit('Source and destination must differ.')
 paths=['data/protocollo_a_v1','scripts/esterni/nbis/bin','scripts/esterni/mcc']
 if a.profile=='demo':
  paths+=['demo/dati','demo/test_set','demo/esempi','outputs/reti/ferrara_v2_notte','outputs/rilevatore_crop_v1/crop','outputs/rilevatore_cnn_v1','outputs/trasferimento_ferrara_v2/native','outputs/closed_ferrara_reti_nuove_v1','outputs/open_set_rifiuto_mirato_validation_v1','outputs/open_set_ferrara_test_v1','outputs/verifiche_ferrara_reti_nuove_v1','outputs/chimere/ferrara_test_fvc2002_v2','outputs/test_finale_v1/nbis']
 else:paths+=['outputs/'+d for d in OUTPUT_DIRS]
 if a.profile in ('training','all'):paths+=['outputs/reti/ferrara_v2_training']
 if a.profile in ('evaluation','all'):paths+=['scripts/esterni/preaddestrati/DMD','scripts/esterni/preaddestrati/JIPNet']
 if a.include_datasets:paths+=['data/originali']
 selected=[];missing=[]
 for relative in sorted(set(paths)):
  p=source/relative
  if not p.exists():missing.append(relative);continue
  selected.append(relative)
  if a.apply:
   dest=ROOT/relative
   if p.is_dir():
    # Read legacy source names with native paths; map every destination component.
    for child in p.rglob('*'):
     if not child.is_file() or any(x in child.parts for x in ('.git','__pycache__')) or child.name=='.DS_Store' or child.suffix in ('.download','.html'):continue
     target=dest/child.relative_to(p);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(child,target)
   else:dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
 print(json.dumps(dict(profile=a.profile,applied=a.apply,selected=selected,missing=missing,warning='Local private import only. These paths are ignored; never force-add them to git. Existing exported artifact hashes refer to original scripts; do not rewrite them to pretend they were produced by this release.'),indent=2))
 if a.apply:
  (ROOT/'demo/session/uploads').mkdir(parents=True,exist_ok=True)
  print('Source code was not copied or modified. Run python tools/doctor.py next.')
if __name__=='__main__':main()
