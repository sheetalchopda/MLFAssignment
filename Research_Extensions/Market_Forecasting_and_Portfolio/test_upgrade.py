import json, unittest
from pathlib import Path
import numpy as np
import pandas as pd
from turnover_risk_upgrade import (feasible, sector_matrix, optimize, utility, fit_garch, garch_forward,
    make_features, schedules, dates_for, risk_panels, coarsen, bl_mean, backtest, ROOT)

O=ROOT/'outputs'
class UpgradeTests(unittest.TestCase):
    def test_labels_mature(self):
        q=pd.read_csv(O/'forecast_refit_audit.csv',parse_dates=['refit_date','last_label_end'])
        self.assertTrue((q.last_label_end<q.refit_date).all()); self.assertTrue((q.train_rows==7560).all())
    def test_common_forecast_dates(self):
        q=pd.read_csv(O/'forecast_horizons.csv');self.assertTrue((q.groupby('Partition').Dates.nunique()==1).all())
        self.assertEqual(set(q.Horizon),{5,10,20})
        p=pd.read_csv(O/'forecast_predictions.csv');self.assertTrue(p.Prediction.notna().all())
    def test_garch_constraints(self):
        q=pd.read_csv(O/'garch_refit_audit.csv',parse_dates=['Refit_Date','History_End']);self.assertTrue((q.History_End<=q.Refit_Date).all())
        self.assertTrue((q.Omega>0).all());self.assertTrue((q.Alpha+q.Beta<=.995001).all());self.assertTrue((q[['Alpha','Beta']]>=0).all().all())
        rng=np.random.default_rng(1);x=rng.normal(0,.02,504);p,_=fit_garch(x);self.assertGreater(garch_forward(x,p),0)
    def test_cost_penalty_optimizer(self):
        sec=np.array(list('AABBCCDDEEFFGGHH'));A=sector_matrix(sec);w=np.ones(len(sec))/len(sec);cov=np.eye(len(sec))*.001
        mu=np.linspace(-.002,.004,len(sec));u,s=optimize(mu,cov,w,A,w,0);v,t=optimize(mu,cov,w,A,w,4)
        self.assertTrue(feasible(u,A));self.assertTrue(feasible(v,A));self.assertLessEqual(abs(v-w).sum(),abs(u-w).sum()+1e-7)
        self.assertGreaterEqual(utility(v,mu,cov,w,4),utility(w,mu,cov,w,4)-1e-8)
    def test_bl_shrinks_uncertain_views(self):
        w=np.ones(15)/15;cov=np.eye(15)*.001;mu=np.linspace(-.04,.04,15);prior=2.5*cov@w
        post=bl_mean(mu,cov,w,np.ones(15)*.1)
        self.assertLess(np.linalg.norm(post-prior),np.linalg.norm(mu-prior))
    def test_constraints_all_risky_targets(self):
        q=pd.read_csv(O/'weights.csv');sector=pd.read_csv(ROOT/'data/nova_market_data.csv',usecols=['Ticker','Sector']).drop_duplicates();q=q.merge(sector,on='Ticker',validate='many_to_one')
        for (part,strategy,date),g in q.groupby(['Partition','Strategy','Signal_Date']):
            w=g.Target_Weight.to_numpy();self.assertTrue(feasible(w,sector_matrix(g.Sector.to_numpy()),2e-6),(part,strategy,date))
    def test_no_trade_carries_shares(self):
        q=pd.read_csv(O/'rebalance_audit.csv');z=q[q.Action=='NO_TRADE'];self.assertGreater(len(z),0);self.assertTrue((abs(z.Turnover)<1e-7).all());self.assertTrue((abs(z.Cost_fraction_pretrade_NAV)<1e-7).all())
        w=pd.read_csv(O/'weights.csv');skip=z[['Partition','Strategy','Signal_Date']];v=w.merge(skip,on=['Partition','Strategy','Signal_Date']);np.testing.assert_allclose(v.Target_Weight,v.Pretrade_Weight,atol=1e-7)
    def test_equal_dates_and_wealth(self):
        r=pd.read_csv(O/'daily_returns.csv',index_col='Date');p=pd.read_csv(O/'portfolio_comparison.csv').query("Partition=='test'").set_index('Strategy');self.assertEqual(len(r),290);self.assertFalse(r.isna().any().any())
        for name in r:self.assertAlmostEqual(float((1+r[name]).prod()-1),float(p.loc[name,'total_return']),places=9)
        np.testing.assert_allclose(r['Equal weight'],r['Equal weight (matched)'],atol=1e-12)
    def test_policy_selection_validation_only(self):
        p=json.loads((O/'design.json').read_text());q=pd.read_csv(O/'validation_policy_grid.csv').sort_values(['sharpe_rf0','Gross_turnover_mean','Hurdle_bps'],ascending=[False,True,True]).iloc[0]
        self.assertEqual(p['turnover_multiplier'],q.Gamma);self.assertEqual(p['no_trade_hurdle_bps'],q.Hurdle_bps)
        f=pd.read_csv(O/'forecast_horizons.csv').query("Partition=='validation'").sort_values(['Rank_IC','MAE_ratio'],ascending=[False,True]);self.assertEqual(p['validation_best_forecast'],f.Model.iloc[0])
        self.assertEqual(p['forecast_gate_passed'],bool(((f.Rank_IC>.03)&(f.Top3_minus_bottom3>0)&(f.MAE_ratio<=1)).any()))
        self.assertFalse(((pd.read_csv(O/'portfolio_comparison.csv').Partition=='validation')&(pd.read_csv(O/'portfolio_comparison.csv').Black_Litterman==True)).any())
    def test_rebalance_holding_schedule(self):
        q=pd.read_csv(O/'rebalance_audit.csv',parse_dates=['Execution_Date','Exit_Date']).query("Partition=='test'")
        for name,g in q.groupby('Strategy'):
            self.assertEqual(g.Holding_sessions.sum(),290)
            self.assertTrue((g.Execution_Date.iloc[1:].to_numpy()==g.Exit_Date.iloc[:-1].to_numpy()).all())
            self.assertEqual(len(g),15 if '20-session holding' in name else 58)
    def test_risk_covariance_positive(self):
        _,close,*_=make_features(ROOT/'data/nova_market_data.csv');a,b,_=dates_for(close);r,_,_=risk_panels(close,[b])
        for cov in r[b].values():self.assertGreater(np.linalg.eigvalsh(cov).min(),0)
    def test_next_close_does_not_change_signal_target(self):
        # For first rebalance, next-day close cannot alter forecast or desired target.
        f,close,*_=make_features(ROOT/'data/nova_market_data.csv');_,b,_=dates_for(close);t=b;e=t+1;x=t+6
        sec=f.drop_duplicates('Ticker').set_index('Ticker').Sector.reindex(close.columns).to_numpy();p=pd.DataFrame([np.linspace(-.01,.02,close.shape[1])],index=[close.index[t]],columns=close.columns)
        risk={t:{'sample':np.eye(close.shape[1])*.001}};sch=[(t,e,x)]
        _,_,_,w=backtest(close,sch,p,risk,sec);modified=close.copy();modified.iloc[e,0]*=1.08
        _,_,_,z=backtest(modified,sch,p,risk,sec)
        np.testing.assert_allclose(w.Target_Weight,z.Target_Weight,atol=1e-12)
if __name__=='__main__':unittest.main()
