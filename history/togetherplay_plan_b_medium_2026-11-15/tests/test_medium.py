import copy
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from activeb.teacher import CachedTeacher
from activeb.providers import FixtureProvider,ProviderError
from activeb.recovery import recover_call
from activeb.pipeline import label_many
from test_teacher import MockProvider, context
from test_pipeline import small_context

class TruncatedProvider(MockProvider):
    def complete(self, messages, schema):
        result=super().complete(messages,schema)
        if len(self.requests)==1:
            result.update(raw='{',finish_reason='incomplete')
        return result

class MediumTests(unittest.TestCase):
    def setUp(self):
        self.temp_root=Path(__file__).resolve().parents[1]/'tmp'/'medium_tests'
        self.temp_root.mkdir(parents=True,exist_ok=True)

    def test_bounded_regeneration_records_cost_and_replays(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as folder:
            cfg={'provider':'fixture','model':'mock','allow_generate':True,'cache_only':False,'retry_incomplete':True,'max_repairs':1}
            teacher=CachedTeacher(cfg,folder,provider=TruncatedProvider())
            trace=teacher.simulate(context(),'personal')
            self.assertEqual(trace['status'],'valid')
            self.assertEqual(trace['calls'],2)
            self.assertEqual(trace['tokens'],60)
            self.assertEqual(len(trace['rounds'][0]['attempts']),2)
            replay=CachedTeacher({**cfg,'cache_only':True},folder,provider=MockProvider())
            self.assertEqual(replay.simulate(context(),'personal'),trace)
            self.assertEqual(replay.calls,0)

    def test_concurrent_context_order_accounting_and_cache(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as folder:
            cfg={'provider':'fixture','model':'fixture','allow_generate':True,'cache_only':False,'max_calls':100,'max_total_tokens':2000000}
            cs=[]
            for i in range(8):
                c=small_context('independent');c['context_id']=f'c{i}'
                cs.append(c)
            teacher=CachedTeacher(cfg,Path(folder)/'cache',provider=FixtureProvider())
            rows=label_many(cs,teacher,Path(folder)/'labels',4)
            self.assertEqual([r['context_id'] for r in rows],[c['context_id'] for c in cs])
            self.assertEqual(teacher.calls,16)
            self.assertEqual(teacher.budget_status()['calls'],16)
            replay=CachedTeacher({**cfg,'cache_only':True},Path(folder)/'cache',provider=FixtureProvider())
            self.assertEqual(label_many(cs,replay,Path(folder)/'labels',4),rows)
            self.assertEqual(replay.calls,0)
            with self.assertRaises(ValueError): label_many([cs[0],cs[0]],teacher,Path(folder)/'labels',4)

    def test_explicit_recovery_preserves_failed_cost_and_replays(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as folder:
            cfg={'provider':'fixture','model':'mock','allow_generate':True,'cache_only':False}
            failed=CachedTeacher(cfg,folder,provider=MockProvider([ProviderError('transport')]))
            with self.assertRaises(ProviderError):failed.simulate(context(),'personal')
            with failed.cache.connect() as db:
                key=db.execute("select key from entries where kind='call' and status='failed'").fetchone()[0]
            recovery=CachedTeacher(cfg,folder,provider=MockProvider())
            with patch('activeb.recovery.CachedTeacher',return_value=recovery):
                record=recover_call(cfg,folder,key)
            replay=CachedTeacher({**cfg,'cache_only':True},folder,provider=MockProvider([RuntimeError('no network')]))
            self.assertEqual(replay.simulate(context(),'personal')['status'],'valid')
            self.assertEqual(replay.calls,0)
            self.assertEqual(replay.budget_status()['calls'],2)
            self.assertEqual(replay.budget_status()['uncertain_or_failed_calls'],1)
            with replay.cache.connect() as db:
                self.assertEqual(db.execute("select status from entries where kind='call' and key=?",(key,)).fetchone()[0],'failed')
            self.assertNotEqual(record['replacement_call_key'],key)
