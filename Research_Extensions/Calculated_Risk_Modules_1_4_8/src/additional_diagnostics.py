"""Supplementary incremental credit and protective-put stress tables.
Run after review.py. Uses only saved policy selections and source rows.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from review import option_price

ROOT=Path(__file__).resolve().parents[1]

def incremental_credit(root,out):
    q=pd.read_csv(out/'m2_policy_selected_rows.csv').merge(
        pd.read_csv(root/'data/nova_loans.csv')[['Customer_ID','Customer_Type','Loan_Amount','Collateral_Value','Default_Flag']],on='Customer_ID',validate='many_to_one')
    q=q[q.is_incremental].copy();q['stress_lgd']=(1-.5*q.Collateral_Value/q.Loan_Amount).clip(.1,.9)
    rows=[]
    for (split,policy),g in q.groupby(['split','policy']):
        for seg in ['All','Corporate','Retail']:
            z=g if seg=='All' else g[g.Customer_Type==seg]; ead=z.Loan_Amount.sum()
            if not len(z):continue
            rows.append(dict(split=split,policy=policy,segment=seg,incremental_loans=len(z),observed_defaults=int(z.Default_Flag.sum()),observed_default_rate=z.Default_Flag.mean(),ead_source_units=ead,weighted_stress_ecl_rate=(z.stress_ecl_rate*z.Loan_Amount).sum()/ead,observed_stress_loss_proxy_rate=(z.Default_Flag*z.stress_lgd*z.Loan_Amount).sum()/ead,positive_assumed_margin_share=(z.illustrative_margin_rate>0).mean()))
    pd.DataFrame(rows).to_csv(out/'m2_incremental_risk.csv',index=False)

def protective_put(root,out):
    d=pd.read_csv(root/'data/nova_options.csv'); x=d[d.Option_ID==7001075].copy();assert x.Option_Type.iloc[0]=='Put'
    s,k,v,t=[float(x[c].iloc[0]) for c in ['Spot','Strike','Volatility','Time_to_Maturity']];q=100;p0=float(option_price(x)[0]);rows=[]
    for spot_shock,vol_shock,days in [(-.20,0,0),(-.10,0,0),(-.05,.05,0),(0,0,0),(.10,0,0),(.20,0,0),(0,-.05,0),(-.10,.10,30),(-.10,-.05,30)]:
        s1=s*(1+spot_shock);v1=max(.001,v+vol_shock);t1=max(0,t-days/365);p1=float(option_price(x,np.array([v1]),np.array([s1]),np.array([t1]))[0]); stock=q*(s1-s);put=q*(p1-p0)
        rows.append(dict(option_id=7001075,underlying=x.Underlying.iloc[0],shares=q,put_units=q,assumed_multiplier=1,spot_shock=spot_shock,vol_shock_abs=vol_shock,elapsed_calendar_days=days,initial_theoretical_premium=p0*q,stock_pnl_source_units=stock,put_pnl_source_units=put,protective_put_pnl_source_units=stock+put,hedge_benefit_source_units=put))
    pd.DataFrame(rows).to_csv(out/'m8_protective_put_stress.csv',index=False)
    pd.DataFrame([dict(option_id=7001075,shares=q,put_units=q,assumed_multiplier=1,spot=s,strike=k,theoretical_premium_per_unit=p0,source_market_premium_per_unit=float(x.Market_Price.iloc[0]),theoretical_expiry_loss_floor_source_units=q*(k-s-p0),source_quote_expiry_loss_floor_source_units=q*(k-s-float(x.Market_Price.iloc[0])),assumptions='Expiry payoff floor conditional on holding matching positions to expiry, no fees, carry, financing, basis, settlement or counterparty risk; not executable quote')]).to_csv(out/'m8_protective_put_expiry_floor.csv',index=False)

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--out',type=Path);a=p.parse_args();root=a.root.resolve();out=a.out or root/'outputs';incremental_credit(root,out);protective_put(root,out)
if __name__=='__main__':main()
