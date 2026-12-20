"""Regression tests. Run python ch5control/test_control.py from the package root."""
import unittest
from pathlib import Path
import tempfile
from verify import verify
from optimize import Farm, cases, check_parity, Search
from search import score
from farm import check_assets, MODELS, FarmPower, SelectedPyWake
import pandas as pd
import numpy as np


class ControlTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        engine=SelectedPyWake(run=None)
        cls.farms={k:Farm(k,engine) for k in cases()}

    def test_archived_commands(self):
        check_assets()
        self.assertEqual(len(self.farms),8)
        self.assertEqual(sum(f.n for f in self.farms.values()),92)
        counts={m:0 for m in MODELS}
        for f in self.farms.values():
            for m in MODELS:
                np.testing.assert_array_equal(f.refs[m]['ratios'][0],1.)
            if check_parity(f):
                for m in MODELS:
                    counts[m]+=int((f.refs[m]['ratios'][1]>1.025).sum())
        self.assertEqual(counts,{'A':24,'D':46})

    def test_unchanged_power_and_replay(self):
        rng=np.random.default_rng(42)
        for f in self.farms.values():
            x=rng.uniform(f.low,f.high,(3,len(f.low)))
            out=f.evaluate(x)
            np.testing.assert_allclose(out['power'],FarmPower.evaluate(f,x),rtol=1.e-10)
            replay=f.replay(x[0],f.evaluate(x[0]))
            for m in MODELS:
                np.testing.assert_allclose(out[m]['ratios'][0],replay[m]['ratios'][0],atol=1.e-9)
            np.testing.assert_allclose(out['D']['ratios'][:,:,3],
                                       out['D']['lines'].max(axis=2)/f.loads.g.max(axis=1))

    def test_enforced_per_turbine_and_per_model(self):
        f=self.farms['1T']
        s=Search(f,1.025)
        self.assertTrue(np.array_equal(s.best['A'][1],f.pmax))
        self.assertTrue(np.array_equal(s.best['D'][1],f.zero))
        self.assertGreater(f.refs['D']['ratios'][1].max(),1.08)
        values=score(np.array([1.,10.,15.]),np.array([1.025,1.025001,1.0]),
                     np.array([False,False,True]),1.025)
        self.assertEqual(np.argmin(values),0)
        self.assertTrue(np.isinf(values[2]))

    def test_invalid_input(self):
        f=self.farms['1T']
        with self.assertRaises(ValueError):
            f.evaluate(f.zero[:-1])
        for bad in [21.,np.nan]:
            x=f.zero.copy()
            x[0]=bad
            with self.assertRaises(ValueError):
                f.evaluate(x)
        with self.assertRaises(ValueError):
            Search(f,.999)
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)/'setpoints.csv'
            pd.DataFrame(dict(case=['1T'],farm=['Tampen_full'],turbine=[1],
                              yaw_deg=[0.],pitch_offset_deg=[0.])).to_csv(out,index=False)
            with self.assertRaises(ValueError):
                verify(out,1.025)

    def test_grid(self):
        f=self.farms['1T']
        s=Search(f,1.025,2)
        s.trial([.250135*f.pmax,.321456*f.pmax],'test')
        for power,x,stage,ratio in s.best.values():
            np.testing.assert_array_equal(x,x.round(2))
            self.assertLessEqual(ratio,1.025)


if __name__=='__main__':
    unittest.main(verbosity=2)
