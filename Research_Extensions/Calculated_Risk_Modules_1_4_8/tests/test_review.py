from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from review import npv_scenario, fraud_counts, choose_fraud_policy, option_price, implied_vol, option_bounds
OUT=ROOT/'outputs'

class ReviewTests(unittest.TestCase):
    def test_model_choice_validation_only(self):
        for file,metric,asc in [('m1_model_comparison.csv','auc',False),('m2_model_comparison.csv','brier',True),('m4_churn_model_comparison.csv','ap',False),('m8_pricing_model_comparison.csv','mae',True)]:
            d=pd.read_csv(OUT/file);v=d.query('split=="validation"');chosen=v.sort_values([metric,'model'],ascending=[asc,True]).iloc[0].model
            self.assertEqual(v.loc[v.selected_on_validation,'model'].tolist(),[chosen])
    def test_original_npv_reconciles(self):
        d=pd.read_csv(ROOT/'baseline/m1_initiative_decisions.csv');_,_,e,_=npv_scenario(d)
        self.assertTrue(np.allclose(e,d.Expected_NPV))
    def test_credit_incremental_screen(self):
        d=pd.read_csv(OUT/'m2_policy_selected_rows.csv');x=d[d.is_incremental].merge(pd.read_csv(ROOT/'data/nova_loans.csv'),on='Customer_ID',validate='many_to_one')
        self.assertTrue((x.stress_ecl_rate<=.07+1e-12).all());self.assertTrue((x.Collateral_Value/x.Loan_Amount>=.4).all())
        self.assertTrue((x.loc[x.policy.str.contains('15%'),'pd']<=.15).all());self.assertTrue((x.loc[x.policy.str.contains('20%'),'pd']<=.20).all())
    def test_credit_counts(self):
        d=pd.read_csv(OUT/'m2_incremental_risk.csv');s=d.query('split=="test" and segment=="All"');x=s[s.policy.str.contains('15%')].iloc[0];self.assertEqual(x.incremental_loans,88);self.assertEqual(x.observed_defaults,14)
    def test_fraud_cost_reconciliation(self):
        d=pd.read_csv(OUT/'m3_new_holdout_queue.csv');s=pd.read_csv(OUT/'m3_policy_stress.csv').query('selected_new_policy and split=="test" and scenario=="Planning stress"').iloc[0]
        c=fraud_counts(d.Fraud_Flag,d.score,s.threshold,.75,500,True)
        for k in ['tp','fp','fn','alerts','cost','saving']: self.assertAlmostEqual(c[k],s[k])
    def test_fraud_selection_and_budget(self):
        d=pd.read_csv(OUT/'m3_policy_stress.csv').query('split=="validation" and scenario=="Planning stress" and policy=="Cost-aware threshold"');s=d.sort_values(['cost','alerts','model']).iloc[0];self.assertTrue(s.selected_new_policy);self.assertTrue((d.alert_rate<=.10+1e-12).all())
        # Include the no-alert action, even when every possible alert loses money.
        y=np.zeros(5);p=np.linspace(.01,.05,5);self.assertGreater(choose_fraud_policy(y,p,cap=1.),p.max())
    def test_option_bounds_and_iv(self):
        d=pd.read_csv(ROOT/'data/nova_options.csv');x=pd.read_csv(OUT/'m8_option_review.csv');lo,hi=option_bounds(d.Spot,d.Strike,d.Time_to_Maturity,d.Interest_Rate,d.Option_Type.eq('Call'))
        self.assertTrue((x.selected_price>=lo-1e-7).all());self.assertTrue((x.selected_price<=hi+1e-7).all())
        p=option_price(d,np.nan_to_num(x.implied_vol.to_numpy(),nan=.2));mask=x.implied_vol.notna();self.assertTrue(np.allclose(p[mask],d.Market_Price[mask],atol=1e-7))
        self.assertEqual(int(x.market_outside_bounds.sum()),359)
    def test_protective_put_accounting(self):
        d=pd.read_csv(OUT/'m8_protective_put_stress.csv');self.assertTrue(np.allclose(d.stock_pnl_source_units+d.put_pnl_source_units,d.protective_put_pnl_source_units))
        self.assertTrue((d[d.spot_shock==-.1].protective_put_pnl_source_units>d[d.spot_shock==-.1].stock_pnl_source_units).all())
    def test_capital_envelope_and_release(self):
        d=pd.read_csv(OUT/'proposed_staged_allocation.csv');self.assertAlmostEqual(d.INR_crore.sum(),1000);self.assertTrue(np.allclose(d.Conditional_initial_stage_cap_INR_crore+d.Remaining_reserved_INR_crore,d.INR_crore));self.assertAlmostEqual(d.Conditional_initial_stage_cap_INR_crore.sum(),58.1);self.assertAlmostEqual(d.Automatic_live_risk_release_INR_crore.sum(),0)

if __name__=='__main__':unittest.main()
