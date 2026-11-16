import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from activeb.common import write_json,file_hash
from socialb.pipeline import generate

class PersistenceTests(unittest.TestCase):
    def test_frozen_json_key_order_replay_preserves_bytes(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            path=Path(tmp)/'label.json'
            write_json(path,{'first':{'role':'u','decision':'accept'},'x':1},True)
            before=file_hash(path)
            write_json(path,{'x':1,'first':{'decision':'accept','role':'u'}},True)
            self.assertEqual(before,file_hash(path))
            with self.assertRaises(FileExistsError):
                write_json(path,{'x':2,'first':{'decision':'accept','role':'u'}},True)

    def test_missing_key_stops_before_run_or_budget_creation(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            project=Path(tmp)
            with patch.dict('os.environ',{},clear=True):
                with self.assertRaisesRegex(RuntimeError,'no request or budget reservation'):
                    generate(project,'openai',allow=True)
            self.assertEqual(list(project.iterdir()),[])

if __name__=='__main__':unittest.main()
