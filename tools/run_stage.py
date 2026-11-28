"""Run maintained stages in isolated processes; never automatically start training."""
import argparse, json, os, subprocess, sys
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[1]))
from repository_paths import Path
from _bootstrap import ROOT
STAGES={
 'train-identifiers':'networks/ferrara_training_v2.py',
 'extend-identifiers':'networks/continue_ferrara_training.py',
 'closed-set':'evaluation/ferrara_network_fusion.py',
 'open-validation':'open_set/ferrara_validation.py',
 'open-test':'open_set/ferrara_test.py',
 'reject-validation':'open_set/targeted_rejection_validation.py',
 'reject-test':'open_set/targeted_rejection_test.py',
 'verification':'evaluation/ferrara_network_verification.py',
 'pretrained-dmd':'pretrained/validation.py',
 'pretrained-afr':'pretrained/afr_validation.py',
 'pretrained-fusion':'pretrained/fusion_validation.py',
 'pretrained-test':'pretrained/selected_test.py',
 'pretrained-open-validation':'open_set/pretrained_validation.py',
 'pretrained-open-test':'open_set/pretrained_test.py',
 'pretrained-verification':'pretrained/verification.py',
 'statistics':'analysis/ferrara_statistics.py',
 'attention':'analysis/ferrara_attention.py',
 'off-grid':'evaluation/offgrid_pilot.py',
 'external-authentic':'evaluation/external_authentic.py',
 'external-generate':'generation/generate_external_ferrara.py',
 'external-closed':'evaluation/external_chimera_test.py',
 'external-open':'open_set/frozen_external.py',
 'detector-ml':'detection/baseline_ml.py',
 'detector-trees':'detection/nonlinear_ml.py',
 'detector-cnn':'detection/image_cnn.py',
 'detector-test':'detection/frozen_test.py',
 'detector-external':'detection/external_test.py',
 'detector-diagnosis':'analysis/external_detector_diagnostics.py',
 'detector-perturbations':'detection/validation_perturbations.py',
 'detector-crop':'detection/crop_comparison.py',
 'detector-crop-test':'detection/test_crop.py',
 'detector-crop-external':'detection/external_crop_test.py',
 'detector-roc':'detection/external_crop_roc_comparison.py',
 'ablation-crop-seeds':'detection/multiseed_crop.py',
 'ablation-overlap':'networks/ferrara_overlap_ablation.py',
 'ablation-overlap-seeds':'networks/multiseed_overlap_ablation.py',
 'audit-detector':'analysis/detector_leakage_audit.py',
}
LAUNCH="import sys,runpy\nfrom pathlib import Path\nroot=Path(sys.argv[1]);script=root/sys.argv[2]\nsys.path[:0]=[str(script.parent)]+[str(p) for p in (root/'scripts').iterdir() if p.is_dir() and p.name!='third_party']\nsys.argv=[str(script)]+sys.argv[3:]\nrunpy.run_path(str(script),run_name='__main__')\n"
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=sorted(STAGES));p.add_argument('arguments',nargs=argparse.REMAINDER);a=p.parse_args();args=a.arguments
 if args[:1]==['--']:args=args[1:]
 if a.stage=='pretrained-dmd' and '--model' not in args:args=['--model','DMDpp']+args
 script='scripts/'+STAGES[a.stage]
 print('Stage:',a.stage,'\nCommand:',sys.executable,script,*args,flush=True)
 env=os.environ.copy();env['PYTHONDONTWRITEBYTECODE']='1';env.setdefault('OMP_NUM_THREADS','4')
 raise SystemExit(subprocess.call([sys.executable,'-c',LAUNCH,str(ROOT),script,*args],cwd=ROOT,env=env))
if __name__=='__main__':main()
