import unittest,json
from pathlib import Path
import pandas as pd,numpy as np
from hft_upgrade import prepare,features,split_days,net_proxy,policy_signal,allocate
from pilot_controls import size_ceiling,ORDER_MAX,DEPTH_FRACTION
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'outputs'
class TestHFT(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d=prepare(pd.read_csv(ROOT/'data/nova_hft_orderbook.zip')); cls.f=features(cls.d); cls.s=split_days(cls.d); cls.e=pd.read_csv(OUT/'test_event_predictions.csv')
    def test_source(self):
        self.assertEqual(len(self.d),120000); self.assertEqual(self.d.Day.nunique(),20); self.assertEqual(int(self.d.duplicated(['Stock','EventDT'],keep=False).sum()),95915)
    def test_no_future_inputs(self):
        self.assertEqual(self.f.shape[1],26); self.assertFalse(any('Future' in x or 'Price_Move_Class' in x or 'ID' in x for x in self.f)); changed=self.d.copy(); changed['Future_Return_100ms']=1; changed['Future_Price_100ms']=1; changed['Price_Move_Class']='FLAT'; pd.testing.assert_frame_equal(self.f,features(changed))
    def test_day_splits(self):
        prev=None
        for k,n in zip(['train','calibration','validation','test'],[10,2,4,4]):
            days=self.d.Day.iloc[self.s[k]]; self.assertEqual(days.nunique(),n)
            if prev is not None:self.assertLess(prev,days.min())
            prev=days.max()
        self.assertEqual(sum(len(v) for v in self.s.values()),120000)
    def test_signal_cost(self):
        np.testing.assert_allclose(policy_signal([3.1,2.9,-3.2,0],[1,1,1,1],[5]*4,1),[1,0,-1,0]); np.testing.assert_allclose(net_proxy([1,-1,0],[5,-5,99],[1,1,1]),[3,3,0]); np.testing.assert_allclose(net_proxy([1],[5],[1],'moderate'),[1.75])
    def test_selection_validation(self):
        grid=pd.read_csv(OUT/'validation_policy_grid.csv'); best=grid[grid.eligible].sort_values('validation_moderate_bps_per_event',ascending=False).iloc[0]; s=json.loads((OUT/'summary.json').read_text()); self.assertEqual(best.policy,s['selected_policy']['policy']); self.assertGreaterEqual(best.moderate_positive_days,3); self.assertGreaterEqual(best.signals,100)
    def test_test_signals(self):
        np.testing.assert_array_equal(self.e.Source_Row_ID,self.d.Source_Row_ID.iloc[self.s['test']]); self.assertEqual(len(self.e),23898); self.assertFalse(self.e.Executable_PnL.any()); self.assertEqual((self.e.Enhanced_selected_signal!=0).sum(),8073)
        np.testing.assert_allclose(self.e.Enhanced_selected_signal,policy_signal(self.e.Predicted_return_bps,self.e.Spread_bps,self.e.Volatility_bps,1.))
    def test_reconcile_results(self):
        s=pd.read_csv(OUT/'policy_stress_comparison.csv')
        for r in s.itertuples():
            net=net_proxy(self.e[r.policy+'_signal'],self.e.Future_return_bps,self.e.Spread_bps,r.scenario); np.testing.assert_allclose(net,self.e[r.policy+'_'+r.scenario+'_proxy_bps'],atol=1e-10); self.assertAlmostEqual(pd.Series(net).groupby(self.e.Day).mean().mean(),r.mean_net_bps_per_event_equal_day,places=10)
    def test_capital(self):
        a=allocate(pd.read_csv(ROOT/'data/m11_board_allocation.csv')); self.assertEqual(a.INR_crore.sum(),1000); self.assertEqual(a.Change_INR_crore.sum(),0); self.assertEqual(a.Automatic_live_risk_release_INR_crore.sum(),0); s=pd.read_csv(OUT/'hft_staged_capital.csv'); self.assertEqual(s.INR_crore.sum(),10); self.assertEqual(s.live_risk_release_now_INR_crore.sum(),0)
    def test_pilot_sizing(self):
        q=size_ceiling([100,100,100],[10000,10000,10000],[5,10,5],5,[1,1,0]); self.assertEqual(q.tolist(),[100,100,0]); s=pd.read_csv(OUT/'pilot_sizing_diagnostics.csv'); self.assertFalse(s.Actual_order_allowed.any()); self.assertTrue((s.Illustrative_max_notional_INR<=ORDER_MAX+1e-6).all()); self.assertTrue((s.Illustrative_max_units<=s.Best_side_size_assumed_shares*DEPTH_FRACTION+1e-6).all())
if __name__=='__main__':unittest.main()
