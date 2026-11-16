import tempfile,unittest
from pathlib import Path
from activeb.common import write_json,write_jsonl,read_jsonl,file_hash
from socialb.qualification import build

class QualificationTests(unittest.TestCase):
    def test_metadata_only_filter_preserves_entire_blocks_and_labels(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as td:
            p=Path(td);out=p/'runs/fixture/datasets';contexts=[]
            for split in ['train','validation','test']:
                rows=[{'block_id':split+str(g),'g':g,'split':split,'u':{'train':1,'validation':2,'test':3}[split],
                    'condition':c,'y':y} for g in [1,2,3] for c,y in [('solo',-.5),('friend_a',-.7),('friend_b',-.8)]]
                contexts+=rows;write_jsonl(out/f'{split}.jsonl',rows)
            write_json(out/'manifest.json',{s:file_hash(out/f'{s}.jsonl') for s in ['train','validation','test']})
            write_jsonl(p/'data/contexts.jsonl',contexts)
            write_json(p/'audits/official_mode_checks.json',{
                '1':{'status':'available','single_player':True,'multiplayer':True},
                '2':{'status':'available','single_player':True,'multiplayer':False},'3':{'status':'unavailable'}})
            result=build(p,'fixture');self.assertEqual(result['retained_rows'],9);self.assertEqual(result['new_llm_calls'],0)
            kept=read_jsonl(p/'runs/fixture_verified/datasets/train.jsonl')
            self.assertEqual({r['g'] for r in kept},{1});self.assertEqual([r['y'] for r in kept],[-.5,-.7,-.8])
            self.assertEqual(build(p,'fixture'),result)
