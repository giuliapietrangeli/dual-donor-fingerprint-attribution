"""Data-free mathematical and import checks; no biometric samples or training."""
import sys, unittest
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[1]))
from repository_paths import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'tools')]
from _bootstrap import activate
activate(ROOT/'scripts/evaluation')
import numpy as np
import finger_protocol as protocol
import mcc_matching as mcc
from pair_scoring import pair_scores

class CoreTests(unittest.TestCase):
 def test_disjoint_split(self):
  groups=protocol.split_fingers(range(1,101));self.assertEqual([len(groups[x]) for x in ['train','validation','test']],[60,20,20]);self.assertEqual(len(set(sum(groups.values(),[]))),100)
 def test_unordered_truth(self):
  self.assertEqual(protocol.pair_outcome([1,2],[2,1]),'correct_pair')
 def test_pair_permutation(self):
  i,j=np.triu_indices(20,1);a=np.random.default_rng(42).random((3,2,20));self.assertTrue(np.array_equal(pair_scores(a,i,j),pair_scores(a[:,::-1],i,j)))
 def test_frame_guard(self):
  from nbis_support import retain
  points=np.array([[1,30,0,80],[20,30,0,80],[99,30,0,80]])
  kept=retain(points,100,100,frame=True);self.assertEqual(len(kept),1);self.assertEqual(kept[0,0],20)
if __name__=='__main__':unittest.main()
