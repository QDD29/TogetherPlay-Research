import copy,tempfile,unittest,json
from pathlib import Path
import torch
from activeb.common import read_jsonl
from activeb.teacher import CachedTeacher
from socialb.data import features
from socialb.environment import settle
from socialb.student import Student,tensors,pair_indices,objective
from socialb.optimizer import allocate

ROOT=Path(__file__).resolve().parents[1]

class SocialTests(unittest.TestCase):
    def setUp(self):torch.manual_seed(17)
    @classmethod
    def setUpClass(cls):cls.cs=read_jsonl(ROOT/'data/contexts.jsonl')[:3]
    def test_solo_features_are_friend_free(self):
        a=self.cs[0];b=copy.deepcopy(a)
        b['personas']['v']['interest']=.123;b['embeddings']['v']=[9.]*len(b['embeddings']['v'])
        self.assertEqual(features(a)['Z_pre'],features(b)['Z_pre'])
    def test_all_models_solo_mask(self):
        r=features(self.cs[0])|{'y':.2,'participation':1}
        for kind in ['mlp','concat_tabm','ptabm_film','friend_editor','editor_no_pair','editor_no_friend']:
            m=Student(kind,sorted(r['X_pre']),sorted(r['Z_pre']['u']))
            x,z,s,_,_=tensors([r],m.xkeys,m.zkeys,device='cpu')
            z2=z.clone();z2[:,1]=1000.
            a=m(x,z,s,True);b=m(x,z2,s,True)
            self.assertTrue(torch.equal(a[0],b[0]));self.assertTrue(torch.equal(a[1],b[1]));self.assertEqual(float(a[2].detach().abs().sum()),0.)
    def test_editor_can_change_social_game(self):
        r=features(self.cs[1])|{'y':.2,'participation':1};m=Student('friend_editor',sorted(r['X_pre']),sorted(r['Z_pre']['u']))
        x,z,s,_,_=tensors([r],m.xkeys,m.zkeys,'cpu');z2=z.clone();z2[:,1]+=.5
        self.assertFalse(torch.equal(m(x,z,s,True)[2],m(x,z2,s,True)[2]))
    def test_unresolved_joint_is_cost_only(self):
        c=self.cs[1];ds=[{'role':r,'decision':'accept','difficulty':d,'role_choice':'flexible','preference_satisfaction':.8,'reason':'test','evidence':[]} for r,d in [('u','easy'),('v','normal')]]
        result=settle(c,{'status':'valid','final_decisions':ds})
        self.assertEqual(result['participation'],0);self.assertAlmostEqual(result['y'],-.062)
    def test_no_double_counting_and_outside_accounting(self):
        c=self.cs[1];ds=[{'role':r,'decision':'accept','difficulty':'normal','role_choice':'flexible','preference_satisfaction':.8,'reason':'test','evidence':[]} for r in ['u','v']]
        result=settle(c,{'status':'valid','final_decisions':ds})
        self.assertAlmostEqual(result['y'],2*(.8-.35)-.062)
        self.assertAlmostEqual(sum(result['individual_net'].values()),result['y'])
    def test_fixture_cache_replay_and_public_snapshot(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as td:
            cfg={'provider':'fixture','allow_generate':True,'cache_only':False,'max_calls':100,'max_total_tokens':1000000,'max_input_tokens':32768,'max_output_tokens':4096}
            t=CachedTeacher(cfg,Path(td));c=copy.deepcopy(self.cs[1])
            for p in c['personas'].values():p.update(interest=.8,social_preference=.8,coordination_tolerance=.1,preferred_difficulty='easy')
            trace=t.simulate(c,'linked');self.assertEqual(trace['status'],'valid');calls=t.calls
            self.assertEqual(t.simulate(c,'linked'),trace);self.assertEqual(t.calls,calls)
            self.assertTrue(all(not v for v in trace['first_observed_public'].values()))
            requests=[json.loads(ms[1]['content']) for ms in t.provider.requests]
            second=[p['public_responses'] for p in requests if p['round']==2]
            self.assertEqual(len(second),2);self.assertEqual(second[0],second[1])
            self.assertEqual([d['decision'] for d in second[0]],['counteroffer','counteroffer'])
    def test_pairloss_backward(self):
        rows=[features(c)|{'y':.1*i,'participation':i%2} for i,c in enumerate(self.cs)]
        m=Student('friend_editor',sorted(rows[0]['X_pre']),sorted(rows[0]['Z_pre']['u']))
        loss=objective(m,tensors(rows,m.xkeys,m.zkeys,'cpu'),pair_indices(rows,'cpu'),True);loss.backward()
        self.assertIsNotNone(m.edit_up.weight.grad)
    def test_allocation_capacity_and_empty_option(self):
        rows=[features(c)|{'y':.3,'prediction':-.1} for c in self.cs]
        self.assertEqual(allocate(rows,device='cpu',smoke=True)['selected_ids'],[])
        for r in rows:r['prediction']=.3
        self.assertEqual(len(allocate(rows,device='cpu',smoke=True)['selected_ids']),1)
    def test_formal_cpu_is_forbidden(self):
        with self.assertRaises(RuntimeError):allocate([],device='cpu')

if __name__=='__main__':unittest.main()
