"""Explicit diversification research overlay for NovaFin Module 6.

Run from anywhere:
  python module6_diversification_audit.py --project /path/to/GroupX_Code --output /path/to/output

This script does not train new ML models or choose parameters on the test set.
It compares the existing held-out portfolio returns/weights with *illustrative*
sector and concentration controls using the same signal dates, forecasts,
pricing data and execution accounting as the reviewed Module 6.

Existing strategy weights and performance are left unchanged. The added
variants are exploratory, not pre-registered or independently validated.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize


def weight_diversification(w: np.ndarray, sectors: np.ndarray) -> dict:
    w=np.asarray(w,dtype=float)
    sec=np.asarray(sectors,dtype=str)
    if len(w)!=len(sec) or abs(w.sum()-1)>1e-6 or w.min()<-1e-8:
        raise ValueError('Invalid long-only fully invested portfolio')
    groups=pd.Series(w).groupby(sec).sum()
    return {'effective_holdings':float(1/(w@w)),
            'hhi':float(w@w),
            'n_names_above_1pct':int((w>0.01).sum()),
            'top_name_pct':float(w.max()*100),
            'top_sector_pct':float(groups.max()*100),
            'n_sectors_above_1pct':int((groups>0.01).sum()),
            'sector_weights':groups.to_dict()}


def constrained_weights(mu:np.ndarray, sigma:np.ndarray, sectors:np.ndarray,
                        stock_cap:float=0.20, sector_cap:float=0.30,
                        min_effective:float=8.0, risk_aversion:float=4.)->tuple[np.ndarray,str]:
    """SLSQP mean/variance optimizer with explicit sector and HHI constraints.

    w>=0, sum(w)=1, w_i<=stock_cap, sum(w_i for sector s)<=sector_cap,
    sum(w_i^2)<=1/min_effective. The latter enforces effective holdings >= minimum.
    """
    mu=np.asarray(mu,float)
    sigma=np.asarray(sigma,float)
    sectors=np.asarray(sectors,dtype=str)
    n=len(mu)
    if sigma.shape != (n,n) or len(sectors)!=n or n < 1:
        raise ValueError('Shapes of mean, covariance, and sector labels must match')
    if not (np.isfinite(mu).all() and np.isfinite(sigma).all()):
        raise ValueError('Nonfinite optimization inputs')
    if not (0 < stock_cap <= 1 and 0 < sector_cap <= 1 and 1 <= min_effective <= n):
        raise ValueError('Invalid diversification constraint parameters')
    if risk_aversion < 0:
        raise ValueError('Risk aversion must be nonnegative')
    uniq=np.unique(sectors)
    A=np.asarray([(sectors==sector).astype(float) for sector in uniq])
    equal=np.full(n,1./n)
    # Sector-neutral starting portfolio: equal sector budgets, equal within sector.
    # Ordinary equal-by-stock is NOT sector neutral (five bank tickers in NovaFin).
    sector_budget=1./len(uniq)
    start=np.asarray([sector_budget/(sectors==s).sum() for s in sectors],float)
    if (start.max()>stock_cap+1e-10 or (A@start).max()>sector_cap+1e-10
        or (start@start)>1/min_effective+1e-10):
        raise ValueError('Sector-neutral starting point violates constraints; choose feasible limits')
    sigma=(sigma+sigma.T)*.5
    mineig=np.linalg.eigvalsh(sigma).min()
    if mineig<0:sigma+=np.eye(n)*(-mineig+1e-10)
    def obj(w): return -float(mu@w) + risk_aversion*float(w@sigma@w)
    def grad(w):return -mu+2*risk_aversion*sigma@w
    result=minimize(obj,start,jac=grad,method='SLSQP',bounds=[(0.,stock_cap)]*n,
        constraints=[
           {'type':'eq','fun':lambda w:float(w.sum()-1.),'jac':lambda w:np.ones(n)},
           {'type':'ineq','fun':lambda w:sector_cap-A@w,'jac':lambda w:-A},
           {'type':'ineq','fun':lambda w:float(1./min_effective-w@w),'jac':lambda w:-2*w},
        ], options={'ftol':1e-11,'maxiter':400})
    w=np.asarray(result.x,float)
    valid=(result.success and np.isfinite(w).all() and abs(w.sum()-1.)<1e-7 and
            w.min()>=-1e-7 and w.max()<=stock_cap+1e-7 and
            (A@w).max()<=sector_cap+1e-7 and w@w<=1./min_effective+1e-7)
    if not valid:
        return start, 'FALLBACK_SECTOR_NEUTRAL: optimizer infeasible or non-converged'
    return w, 'CONSTRAINED_FEASIBLE'


def run(project:Path, output:Path, stock_cap:float=.20,sector_cap:float=.30,
        min_effective:float=8., cost_bps:float=10.):
    project=Path(project);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(project/'src'))
    from market_modules import RebalanceEvent, simulate_schedule, performance
    market=pd.read_csv(project/'data/nova_market_data.csv',usecols=['Date','Ticker','Sector','Close'])
    market['Date']=pd.to_datetime(market['Date'])
    identity=market[['Ticker','Sector']].drop_duplicates().set_index('Ticker').Sector
    close=market.pivot(index='Date',columns='Ticker',values='Close').sort_index()
    tickers=close.columns
    sector_codes=identity.reindex(tickers).to_numpy(dtype=str)
    forecasts=pd.read_csv(project/'outputs/m5_market_predictions.csv')
    forecasts['Date']=pd.to_datetime(forecasts.Date)
    pred=forecasts.pivot(index='Date',columns='Ticker',values='pred5d').reindex(columns=tickers)
    original=pd.read_csv(project/'outputs/m6_all_weights.csv')
    original['Signal_Date']=pd.to_datetime(original.Signal_Date)
    originals=[]; sector_rows=[]; weights_rows=[]
    for (strategy,date),g in original.groupby(['Strategy','Signal_Date'],sort=True):
        g=g.set_index('Ticker').reindex(tickers)
        for kind,col in [('target','Target_Weight'),('post_holding','End_Weight')]:
            metrics=weight_diversification(g[col].to_numpy(dtype=float),sector_codes)
            originals.append({'Strategy':strategy,'Signal_Date':date,'Position':kind,
                **{k:v for k,v in metrics.items() if k!='sector_weights'}})
            for s,v in metrics['sector_weights'].items():
                sector_rows.append({'Strategy':strategy,'Signal_Date':date,'Position':kind,
                                    'Sector':s,'Sector_Weight':v})
    dates=close.index
    baseline_events=pd.read_csv(project/'outputs/m6_rebalance_portfolios.csv')
    baseline_events=baseline_events[baseline_events.Strategy=='Equal weight'].copy()
    baseline_events['Signal_Date']=pd.to_datetime(baseline_events.Signal_Date)
    baseline_events['Execution_Date']=pd.to_datetime(baseline_events.Execution_Date)
    baseline_events['Exit_Date']=pd.to_datetime(baseline_events.Exit_Date)
    strategies=['Markowitz + diversification limits', 'ML + diversification limits']
    sched={s:[] for s in strategies}
    rets=close.pct_change(fill_method=None)
    for row in baseline_events.itertuples():
        i=dates.get_loc(row.Signal_Date)
        ex=dates.get_loc(row.Execution_Date)
        end=dates.get_loc(row.Exit_Date)
        hist=rets.iloc[i-59:i+1]
        if len(hist)!=60 or hist.isna().any().any():raise AssertionError('Invalid history window')
        cov=hist.cov().to_numpy()*5+np.eye(len(tickers))*1e-7
        traditional_mu=hist.mean().to_numpy()*5
        ml_mu=pred.loc[row.Signal_Date].to_numpy()
        if not np.isfinite(ml_mu).all():raise AssertionError(f'Missing ML score on {row.Signal_Date}')
        for name,mu in zip(strategies,[traditional_mu,ml_mu]):
            w,status=constrained_weights(mu,cov,sector_codes,stock_cap,sector_cap,min_effective)
            sched[name].append(RebalanceEvent(i,ex,end,w,status))
    new_returns={}; new_metrics={}; fallback={}; events_rows=[]
    for name,events in sched.items():
        r, rows, wrows=simulate_schedule(close,events,cost_bps)
        new_returns[name]=r
        new_metrics[name]=performance(r.to_numpy(),cost_bps)
        fallback[name]=sum(e.solver_status.startswith('FALLBACK') for e in events)
        for rr in rows:rr['Strategy']=name
        events_rows.extend(rows)
        for wr in wrows:
            wr['Strategy']=name
            weights_rows.append(wr)
    wout=pd.DataFrame(weights_rows)
    all_metrics=originals.copy()
    for (strategy,date),g in wout.groupby(['Strategy','Signal_Date'],sort=True):
        g=g.set_index('Ticker').reindex(tickers)
        for kind,col in [('target','Target_Weight'),('post_holding','End_Weight')]:
            metrics=weight_diversification(g[col].to_numpy(dtype=float),sector_codes)
            all_metrics.append({'Strategy':strategy,'Signal_Date':date,'Position':kind,
                **{k:v for k,v in metrics.items() if k!='sector_weights'}})
            for s,v in metrics['sector_weights'].items():
                sector_rows.append({'Strategy':strategy,'Signal_Date':date,'Position':kind,
                                    'Sector':s,'Sector_Weight':v})
    audit=pd.DataFrame(all_metrics)
    audit.to_csv(output/'m6_concentration_by_rebalance.csv',index=False)
    sec_df=pd.DataFrame(sector_rows)
    sec_df.to_csv(output/'m6_sector_exposures.csv',index=False)
    wout.to_csv(output/'m6_diversified_portfolio_weights.csv',index=False)
    pd.DataFrame(events_rows).to_csv(output/'m6_diversified_rebalances.csv',index=False)
    pd.DataFrame(new_returns).to_csv(output/'m6_diversified_daily_returns.csv',index_label='Date')
    original_returns=pd.read_csv(project/'outputs/m6_daily_net_returns.csv',index_col='Date',parse_dates=True)
    if not all(len(r)==len(original_returns) and r.index.equals(original_returns.index) for r in new_returns.values()):
        raise AssertionError('Strategy dates differ: must compare like for like')
    original_returns['Markowitz + diversification limits']=new_returns[strategies[0]]
    original_returns['ML + diversification limits']=new_returns[strategies[1]]
    original_returns.to_csv(output/'m6_all_strategy_daily_returns.csv',index_label='Date')
    summaries=[]
    for strategy,grp in audit[audit.Position=='target'].groupby('Strategy'):
        post=audit[(audit.Position=='post_holding')&(audit.Strategy==strategy)]
        if strategy in new_metrics:
            perf=new_metrics[strategy]
        else:
            perf=performance(original_returns[strategy].to_numpy(),cost_bps)
        summaries.append({'Strategy':strategy,'Mean_Effective_Holdings':grp.effective_holdings.mean(),
              'Minimum_Effective_Holdings':grp.effective_holdings.min(),
              'Mean_Top_Sector_Percent':grp.top_sector_pct.mean(),
              'Worst_Top_Sector_Percent':grp.top_sector_pct.max(),
              'Max_Post_Holding_Sector_Percent':post.top_sector_pct.max(),
              'Mean_Names_Above_1Pct':grp.n_names_above_1pct.mean(),
              'Mean_Sectors_Above_1Pct':grp.n_sectors_above_1pct.mean(),
              'Total_Return_Percent':100*perf['total_return'],
              'Annualized_Volatility_Percent':100*perf['annualized_volatility'],
              'Sharpe_RF0':perf['sharpe_rf0'],
              'Max_Drawdown_Percent':100*perf['max_drawdown'],
              'Solver_Fallbacks':fallback.get(strategy,None)})
    summary=pd.DataFrame(summaries)
    summary.to_csv(output/'m6_diversification_summary.csv',index=False)
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter
    top=summary.sort_values('Mean_Effective_Holdings',ascending=False)
    fig, axes=plt.subplots(1,2,figsize=(12,4.8))
    axes[0].barh(top.Strategy,top.Mean_Effective_Holdings)
    axes[0].invert_yaxis();axes[0].set_xlabel('Effective number of holdings (higher = less concentration)')
    axes[0].set_xlim(0,16)
    axes[0].axvline(min_effective,ls='--',color='grey',alpha=.7,label='New limit: >=8')
    axes[0].legend(loc='lower right',fontsize=8)
    axes[1].barh(top.Strategy,top.Worst_Top_Sector_Percent)
    axes[1].invert_yaxis();axes[1].set_xlabel('Worst target sector allocation (%)')
    axes[1].set_xlim(0,80)
    axes[1].axvline(sector_cap*100,ls='--',color='grey',alpha=.7,label='New limit: <=30%')
    axes[1].legend(loc='lower right',fontsize=8)
    fig.suptitle('Diversification audit: original vs exploratory explicit constraints',fontsize=13)
    fig.tight_layout();fig.savefig(output/'m6_diversification_comparison.png',dpi=160,bbox_inches='tight');plt.close(fig)
    policy={ 'stock_cap':stock_cap,'sector_cap':sector_cap,'min_effective_holdings':min_effective,
      'risk_aversion':4.,'covariance_lookback_sessions':60,'fee_bps':cost_bps,
      'rebalance_interval_sessions':5,'signal_to_execution_delay_sessions':1,
      'strategy_comparison_scope':'retrospective synthetic-market research; not an investment deployment approval',
      'parameter_status':'Illustrative pre-specified overlay for discussion, not tuned on holdout performance',
      'market_data_quality_gate':'Unresolved OHLC/macro consistency defects; do not deploy',
      'total_rebalances':len(baseline_events),'fallback_counts':fallback}
    (output/'m6_diversification_assumptions.json').write_text(json.dumps(policy,indent=2))
    print(summary.round(4).to_string(index=False));print('Saved outputs to',output)
    return summary

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--project',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--stock-cap',type=float,default=.20)
    ap.add_argument('--sector-cap',type=float,default=.30)
    ap.add_argument('--min-effective',type=float,default=8.)
    args=ap.parse_args()
    run(args.project,args.output,args.stock_cap,args.sector_cap,args.min_effective)
