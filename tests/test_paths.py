"""English path migration and byte-preserving legacy-artifact compatibility."""
import json
import sys
import tempfile
import unittest
from pathlib import Path as NativePath
ROOT=NativePath(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from repository_paths import Path,translate_relative

class MigrationTests(unittest.TestCase):
 def test_source_module_path(self):
  self.assertEqual(translate_relative('scripts/reti/duale_overlap.py'),'scripts/networks/dual_overlap.py')
 def test_artifact_path(self):
  self.assertEqual(translate_relative('outputs/chimere/ferrara_test_fvc2002_v2/manifest.json'),'outputs/generation/ferrara_test_fvc2002_v2/manifest.json')
 def test_idempotent(self):
  path='scripts/evaluation/ferrara_network_fusion.py'
  self.assertEqual(translate_relative(translate_relative(path)),path)
 def test_model_and_schema_names_preserved(self):
  self.assertEqual(translate_relative('Frammenti'),'Frammenti')
  schema={'best_validation_folder':'outputs/reti/ferrara_v2_notte/Frammenti','MCC regionale':{'soglia':.5}}
  before=json.dumps(schema);translate_relative(schema['best_validation_folder']);self.assertEqual(json.dumps(schema),before)
 def test_legacy_reference_reads_english_file_without_editing_manifest(self):
  with tempfile.TemporaryDirectory() as folder:
   root=Path(folder);target=root/'data/protocol_a_v1/images.csv';target.parent.mkdir(parents=True);target.write_bytes(b'synthetic metadata only\n')
   manifest=NativePath(folder)/'manifest.json';raw=b'{"path":"data/protocollo_a_v1/immagini.csv"}'
   manifest.write_bytes(raw);entry=json.loads(manifest.read_text())
   self.assertEqual((root/entry['path']).read_bytes(),target.read_bytes());self.assertEqual(manifest.read_bytes(),raw)
if __name__=='__main__':unittest.main()
