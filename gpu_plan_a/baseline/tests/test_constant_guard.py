"""Meaningful gates for the one-time, train-only constant direction guard."""
import sys
import time
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'scripts'))
from constant_feature_guard import strict_constant_mask,project_copy,predict,explicit_normalization_mask_members,write_json
from togetherplay.models import FeatureLayout,build_model
from togetherplay.factorized import CandidateBatch,FactorizedPredictor

class ConstantGuardTests(unittest.TestCase):
    def fixture(self,kind='tabm',branches=4):
        rng=np.random.default_rng(111)
        layout=FeatureLayout(3,2,6,2,action_swap=[0,1,3,2,4,5],context_swap=[1,0])
        x=rng.normal(size=(60,layout.input_dim)).astype(np.float32)
        x[:,6]=1.0;x[:,8]=0.0
        mean=x.mean(0);scale=np.maximum(x.std(0),.01)
        torch.manual_seed(77)
        m=build_model(kind,layout,width=7,depth=2,branches=branches,dropout=.1,mean=mean,scale=scale).eval()
        return x,layout,m

    def test_union_of_original_and_swapped_roles(self):
        x,l,m=self.fixture();x[:,0]=2.0
        m.set_normalization(x.mean(0),np.maximum(x.std(0),.01))
        mask=strict_constant_mask(x,l,m.input_mean.numpy(),m.input_scale.numpy())
        self.assertEqual(mask.tolist(),[6,8]);self.assertNotIn(0,mask)

    def test_constant_not_equal_to_checkpoint_mean_is_not_dropped(self):
        x,l,m=self.fixture();mean=m.input_mean.numpy().copy();mean[6]=.99999
        mask=strict_constant_mask(x,l,mean,m.input_scale.numpy())
        self.assertEqual(mask.tolist(),[8])

    def test_near_constant_is_not_dropped(self):
        x,l,m=self.fixture();x[0,6]=np.nextafter(np.float32(1),np.float32(2))
        mask=strict_constant_mask(x,l,m.input_mean.numpy(),m.input_scale.numpy())
        self.assertEqual(mask.tolist(),[8])

    def test_original_roles_with_different_constants_are_not_dropped(self):
        x,l,m=self.fixture();x[:,0]=2.;x[:,3]=3.
        m.set_normalization(x.mean(0),np.maximum(x.std(0),.01))
        mask=strict_constant_mask(x,l,m.input_mean.numpy(),m.input_scale.numpy())
        self.assertNotIn(0,mask);self.assertNotIn(3,mask)

    def test_projection_support_invariance_and_mask_equivalence(self):
        for kind,k in [('plain_mlp',1),('symmetric_mlp',1),('independent_ensemble',4),('tabm',1),('tabm',4),('tabm',8),('tabm',16)]:
            with self.subTest(kind=kind,branches=k):
                x,l,m=self.fixture(kind,k);mask=strict_constant_mask(x,l,m.input_mean.numpy(),m.input_scale.numpy())
                before={n:v.clone() for n,v in m.state_dict().items()};g,names=project_copy(m,mask)
                self.assertTrue(all(torch.equal(before[n],v) for n,v in m.state_dict().items()))
                self.assertEqual(len(names),4 if kind=='independent_ensemble' else 1)
                self.assertLessEqual(float(np.max(np.abs(predict(m,x,members=True)-predict(g,x,members=True)))),1e-6)
                xp=x.copy();xp[:,6]=0;xp[:,8]=1
                p=predict(g,xp,members=True);q=explicit_normalization_mask_members(m,xp,mask)
                self.assertLessEqual(float(np.max(np.abs(p-q))),1e-6)
                if m.symmetric:
                    self.assertLessEqual(float(np.max(np.abs(p-predict(g,l.swap(xp),members=True)))),1e-6)

    def test_factorization_includes_unseen_constants_and_noop(self):
        for kind,k in [('plain_mlp',1),('symmetric_mlp',1),('independent_ensemble',4),('tabm',8)]:
            with self.subTest(kind=kind):
                x,l,m=self.fixture(kind,k);mask=strict_constant_mask(x,l,m.input_mean.numpy(),m.input_scale.numpy());g,_=project_copy(m,mask)
                rng=np.random.default_rng(83);u=rng.normal(size=(9,3)).astype(np.float32);games=rng.normal(size=(6,2)).astype(np.float32);games[:,0]=[0,1,0,1,1,0]
                c=CandidateBatch(np.array([0,1,2,4]),np.array([0,2,3,4]),np.array([0,1,2,3]),np.array([1,2,3,0]),rng.normal(size=(4,2)).astype(np.float32))
                f=FactorizedPredictor(g,u,games);ordinary=f.predict_ordinary(c,return_members=True);fact=f.predict_members(c)
                self.assertLessEqual(float((ordinary-fact).abs().max()),1e-6)

    def test_bad_inputs_rejected(self):
        x,l,m=self.fixture()
        with self.assertRaises(ValueError):strict_constant_mask(x[:0],l,m.input_mean.numpy(),m.input_scale.numpy())
        with self.assertRaises(ValueError):project_copy(m,[6,6])
        with self.assertRaises(ValueError):project_copy(m,[m.layout.input_dim])

if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1);start=time.perf_counter()
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(ConstantGuardTests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    write_json(ROOT/'audit/constant_guard_tests.json',dict(status='PASS' if result.wasSuccessful() else 'FAIL',tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),torch_version=torch.__version__,elapsed_seconds=time.perf_counter()-start,scope='Synthetic fixtures and structural tests before guard application; subtests cover all neural architectures and role-sensitive edge cases.'))
    sys.exit(0 if result.wasSuccessful() else 1)
