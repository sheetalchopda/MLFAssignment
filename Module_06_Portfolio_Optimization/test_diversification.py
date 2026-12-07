"""Verification for the explicit sector and concentration overlay."""
import unittest
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent))
from module6_diversification_audit import constrained_weights, weight_diversification

class TestDiversification(unittest.TestCase):
    def setUp(self):
        self.sectors=np.array(['Banking']*5+['Consumer']*3+['IT']*2+['Auto','Energy','Healthcare','Industrials','Telecom'])
        self.mu=np.linspace(.001,.05,len(self.sectors))
        r=np.random.default_rng(2026).normal(size=(80,len(self.sectors)))
        self.sigma=np.cov(r,rowvar=False)*.005 +np.eye(len(self.sectors))*1e-6
    def test_new_optimizer_enforces_all_constraints(self):
        w,status=constrained_weights(self.mu,self.sigma,self.sectors)
        self.assertEqual(status,'CONSTRAINED_FEASIBLE')
        self.assertAlmostEqual(w.sum(),1.,places=6)
        self.assertGreaterEqual(w.min(),-1e-7)
        self.assertLessEqual(w.max(),.2000001)
        metrics=weight_diversification(w,self.sectors)
        self.assertGreaterEqual(metrics['effective_holdings'],8-1e-5)
        self.assertLessEqual(metrics['top_sector_pct'],30.00001)
    def test_rejects_infeasible_policy(self):
        with self.assertRaises(ValueError):
            constrained_weights(self.mu,self.sigma,self.sectors,stock_cap=.05)
    def test_concentration_identifies_equal_by_stock_sector_imbalance(self):
        w=np.full(len(self.sectors),1/len(self.sectors))
        metrics=weight_diversification(w,self.sectors)
        self.assertAlmostEqual(metrics['effective_holdings'],15.)
        self.assertAlmostEqual(metrics['top_sector_pct'],100/3)
    def test_shapes_are_rejected(self):
        with self.assertRaises(ValueError):
            constrained_weights(self.mu,self.sigma[:3,:3],self.sectors)

if __name__=='__main__': unittest.main()
