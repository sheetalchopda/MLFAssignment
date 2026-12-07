"""Research adaptation of AnnaSkarpalezou/Portfolio-Optimization-using-Machine-Learning.

Original ideas: moving-average forecasts, PCA + linear regression, risk-aware
optimization, and a sparse asset universe.  This is an independent, guarded
implementation for NovaFin, NOT copied source code.

Leakage policy: train/validation/test are chronological with a six-session purge;
PCA/scaling and Ridge are trained on the TRAIN split only. Signal t is computed
using information observable at the close of t; the portfolio executes at t+1
close, holds fixed shares for five sessions, and pays self-financing fees.

Usage from extracted GroupX_Code root:
  python Module_06_Portfolio_Optimization/github_portfolio_methods.py --project . \
    --output Module_06_Portfolio_Optimization/github_methods_outputs
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FEATURES = ["Ticker", "Sector", "Daily_Return", "Momentum_20D", "Volatility_20D",
            "Log_Volume", "Price_to_SMA20", "Price_to_SMA60",
            "Factor_PC1", "Factor_PC2", "Factor_PC3"]
SEED=2026


def make_panel(path:Path):
    frame=pd.read_csv(path)
    frame['Date']=pd.to_datetime(frame['Date'])
    if frame.duplicated(['Date','Ticker']).any():
        raise ValueError('Duplicated Date/Ticker row')
    if frame.Close.isna().any() or (frame.Close<=0).any():
        raise ValueError('Close prices must be positive and non-missing')
    if frame.Volume.isna().any() or (frame.Volume<0).any():
        raise ValueError('Volume values must be non-negative')
    inconsistent=frame.groupby('Ticker').Sector.nunique()
    if inconsistent.max()!=1:raise ValueError('Inconsistent sector mapping')
    frame=frame.sort_values(['Ticker','Date']).copy()
    close=frame.pivot(index='Date',columns='Ticker',values='Close').sort_index()
    if close.isna().any().any():raise ValueError('Incomplete price panel')
    g=frame.groupby('Ticker',sort=False)
    frame['Daily_Return']=g.Close.pct_change(fill_method=None)
    frame['Momentum_20D']=g.Close.transform(lambda z:z/z.shift(20)-1)
    frame['Volatility_20D']=frame.groupby('Ticker').Daily_Return.transform(lambda s:s.rolling(20).std())
    frame['Log_Volume']=np.log1p(frame.Volume)
    frame['Price_to_SMA20']=frame.Close/g.Close.transform(lambda z:z.rolling(20).mean())-1
    frame['Price_to_SMA60']=frame.Close/g.Close.transform(lambda z:z.rolling(60).mean())-1
    # Unlike the repository's price-level moving-average predictions, the
    # rolling daily-return average is mapped explicitly into our five-day
    # execution-to-exit return horizon. These are fixed, causal baselines.
    frame['MA60_Pred_5D']=frame.groupby('Ticker').Daily_Return.transform(
        lambda z:(1+z.rolling(60).mean())**5-1)
    frame['MA252_Pred_5D']=frame.groupby('Ticker').Daily_Return.transform(
        lambda z:(1+z.rolling(252).mean())**5-1)
    frame['Target_5D']=g.Close.transform(lambda z:z.shift(-6)/z.shift(-1)-1)
    return frame,close


def factor_scores(close:pd.DataFrame, train_dates:np.ndarray, components:int=3):
    """Global factor loadings are fitted once, only on training dates."""
    daily=close.pct_change(fill_method=None).dropna()
    training=daily.loc[daily.index.isin(train_dates)]
    if len(training) < components+1:raise ValueError('Too few train dates for PCA')
    scl=StandardScaler().fit(training)
    pca=PCA(n_components=components,svd_solver='full').fit(scl.transform(training))
    factors=pca.transform(scl.transform(daily))
    factor_frame=pd.DataFrame(factors,index=daily.index,columns=[f'Factor_PC{i+1}' for i in range(components)])
    return factor_frame, {'explained_variance_ratio':pca.explained_variance_ratio_.tolist(),
                          'fit_first_date':str(training.index.min().date()),
                          'fit_last_date':str(training.index.max().date()),
                          'components':int(components), 'fit_rows':int(len(training))}


def score_forecasts(data:pd.DataFrame,prediction_col:str,partition:np.ndarray):
    sub=data[data.Date.isin(partition) & data.Target_5D.notna() & data[prediction_col].notna()]
    y=sub.Target_5D.to_numpy();p=sub[prediction_col].to_numpy()
    ic=[]
    for _, g in sub.groupby('Date'):
        if g[prediction_col].nunique()>1 and g.Target_5D.nunique()>1:
            ic.append(float(g[prediction_col].corr(g.Target_5D,method='spearman')))
    return {'MAE':float(mean_absolute_error(y,p)),
            'RMSE':float(np.sqrt(mean_squared_error(y,p))),
            'Avg_Rank_IC':float(np.mean(ic)) if ic else None,
            'Rows':int(len(sub))}


def fit_forecasting_models(market:pd.DataFrame,close:pd.DataFrame):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
    from market_modules import purge_split_dates
    split=purge_split_dates(close.index.to_numpy())
    factor_frame,factor_meta=factor_scores(close,split['train'])
    market=market.merge(factor_frame,left_on='Date',right_index=True,how='left',validate='many_to_one')
    eligible=market[FEATURES+['Target_5D']].notna().all(axis=1)
    train=eligible & market.Date.isin(split['train'])
    valid=eligible & market.Date.isin(split['validation'])
    test=eligible & market.Date.isin(split['test'])
    if train.sum()<1000 or valid.sum()<100 or test.sum()<100:raise ValueError('Not enough samples in split')
    cat=['Ticker','Sector']; num=[f for f in FEATURES if f not in cat]
    preprocessing=ColumnTransformer([
        ('num',Pipeline([('imp',SimpleImputer(strategy='median')),('sc',StandardScaler())]),num),
        ('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cat)],sparse_threshold=0)
    model=Pipeline([('features',preprocessing),('ridge',Ridge(alpha=200.))])
    model.fit(market.loc[train,FEATURES],market.loc[train,'Target_5D'])
    market['PCA_Ridge_Pred_5D']=np.nan
    ready=market[FEATURES].notna().all(axis=1)
    market.loc[ready,'PCA_Ridge_Pred_5D']=model.predict(market.loc[ready,FEATURES])
    train_avg=float(market.loc[train,'Target_5D'].mean())
    market['Train_Mean_Pred_5D']=train_avg
    summary=[]
    for name,col in [('Training-mean benchmark','Train_Mean_Pred_5D'),
                     ('Moving average 60 sessions','MA60_Pred_5D'),
                     ('Moving average 252 sessions','MA252_Pred_5D'),
                     ('PCA + Ridge regression','PCA_Ridge_Pred_5D')]:
        for part,dates in [('validation',split['validation']),('test',split['test'])]:
            score=score_forecasts(market,col,dates)
            summary.append({'Method':name,'Partition':part,**score})
    details={'factor_pca':factor_meta,'train_target_mean_5d':train_avg,
             'train_rows':int(train.sum()),'validation_rows':int(valid.sum()),
             'test_rows':int(test.sum()),'split_clock':'Close(t) signals, Close(t+1) execution, Close(t+6) exit',
             'purge_sessions':6,'ridge_alpha':200.,
             'input_columns':FEATURES,
             'feature_exclusions':'Original OHLC, supplied Return/Momentum/Volatility and inconsistent shared-macro fields are deliberately not used',
             'model_choice_policy':'Treat variants as challengers; do not select strategies by test return or claim a fresh independent holdout',
             'post_hoc_disclosure':'Research extensions were chosen after studying the original synthetic test set.'}
    return market,split,pd.DataFrame(summary),details


def topk_diversified_universe(scores:np.ndarray, sectors:np.ndarray,k:int=10)->np.ndarray:
    """Select at most k stocks, retaining the best signal in each sector."""
    signal=np.asarray(scores,float); sect=np.asarray(sectors)
    if len(signal)!=len(sect) or not np.isfinite(signal).all():raise ValueError('Invalid selection scores')
    if k<np.unique(sect).size:raise ValueError('Cardinality k below number of sectors')
    order=np.argsort(-signal,kind='stable')
    chosen=[]
    for j in order:
        if sect[j] not in sect[chosen]:chosen.append(int(j))
    for j in order:
        if len(chosen)>=k:break
        if int(j) not in chosen:chosen.append(int(j))
    return np.asarray(chosen,dtype=int)


def sharpe_diversified(mu:np.ndarray,cov:np.ndarray,sectors:np.ndarray,
                       cap:float=.20, sector_cap:float=.30, min_effective:float=8,
                       covariance_floor:float=1e-10):
    """Genuine ex-ante Sharpe maximization under convex diversification constraints.

    Sharpe objective is nonlinear; multiple deterministic starts protect against
    local convergence. The concentration constraint is an HHI upper bound.
    """
    mu=np.asarray(mu,float);cov=np.asarray(cov,float);sec=np.asarray(sectors)
    n=len(mu)
    if n < 1 or cov.shape!=(n,n) or n!=len(sec) or not np.isfinite(mu).all() or not np.isfinite(cov).all():
        raise ValueError('Invalid Sharpe optimizer inputs')
    if cap <=0 or sector_cap <=0 or min_effective<1 or min_effective>n:
        raise ValueError('Invalid constraint parameters')
    uniq=np.unique(sec)
    A=np.asarray([(sec==name).astype(float) for name in uniq])
    start=np.array([1/len(uniq)/(sec==s).sum() for s in sec])
    if start.max()>cap+1e-8 or (A@start).max()>sector_cap+1e-8 or start@start>1/min_effective+1e-8:
        raise ValueError('Cannot find feasible sector-neutral starting point')
    cov=(cov+cov.T)/2
    v=np.linalg.eigvalsh(cov).min()
    if v < covariance_floor:cov=cov+np.eye(n)*(covariance_floor-v)
    def obj(w):
        variance=max(float(w@cov@w),covariance_floor)
        return -float(mu@w)/np.sqrt(variance)
    def jac(w):
        var=max(float(w@cov@w),covariance_floor)
        sig=float(np.sqrt(var));m=float(mu@w)
        return -(mu/sig-m*(cov@w)/(var*sig))
    cons=[{'type':'eq','fun':lambda w:w.sum()-1.,'jac':lambda w:np.ones(n)},
          {'type':'ineq','fun':lambda w:sector_cap-A@w,'jac':lambda w:-A},
          {'type':'ineq','fun':lambda w:1/min_effective-w@w,'jac':lambda w:-2*w}]
    seed_positions=[start]
    eq=np.full(n,1/n)
    if eq.max()<=cap and (A@eq).max()<=sector_cap and eq@eq<=1/min_effective:
        seed_positions.append(eq)
    best=None
    for seed in seed_positions:
        fit=minimize(obj,seed,jac=jac,bounds=[(0,cap)]*n,constraints=cons,
                     method='SLSQP',options={'maxiter':300,'ftol':1e-10})
        w=np.asarray(fit.x,float)
        feasible=(fit.success and np.isfinite(w).all() and abs(w.sum()-1)<1e-6 and
                  w.min()>=-1e-7 and w.max()<=cap+1e-6 and
                  (A@w).max()<=sector_cap+1e-6 and w@w<=1/min_effective+1e-6)
        if feasible and (best is None or obj(w)<obj(best)):
            best=w
    if best is None:return start,'FALLBACK_SECTOR_NEUTRAL'
    return best,'SHARPE_FEASIBLE'


def run(project:Path, output:Path,cost_bps:float=10.,include_sparse:bool=True):
    project=Path(project).resolve(); output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(project/'src'))
    from market_modules import RebalanceEvent,simulate_schedule,performance
    from module6_diversification_audit import constrained_weights,weight_diversification
    market,close=make_panel(project/'data/nova_market_data.csv')
    predictions,split,forecast_stats,config=fit_forecasting_models(market,close)
    forecast_stats.to_csv(output/'github_methods_forecast_comparison.csv',index=False)
    predictions.loc[predictions.Date.isin(split['test']),
      ['Date','Ticker','Target_5D','MA60_Pred_5D','MA252_Pred_5D','PCA_Ridge_Pred_5D']].to_csv(
        output/'github_methods_test_predictions.csv',index=False)
    benchmarks=pd.read_csv(project/'outputs/m6_rebalance_portfolios.csv',parse_dates=['Signal_Date','Execution_Date','Exit_Date'])
    benchmarks=benchmarks[benchmarks.Strategy=='Equal weight']
    if len(benchmarks)<2:raise ValueError('Missing reference schedule')
    sectors=market.drop_duplicates('Ticker').set_index('Ticker').Sector.reindex(close.columns).to_numpy()
    ret_panel=close.pct_change(fill_method=None)
    pred_panels={key:predictions.pivot(index='Date',columns='Ticker',values=key).reindex(columns=close.columns)
                 for key in ['MA60_Pred_5D','PCA_Ridge_Pred_5D']}
    names=['Moving average + diversified MV','PCA Ridge + diversified MV','PCA Ridge + diversified Sharpe']
    if include_sparse:names.append('PCA Ridge + Sharpe + top10')
    events={k:[] for k in names}
    for event in benchmarks.itertuples():
        signal=close.index.get_loc(event.Signal_Date)
        ex=close.index.get_loc(event.Execution_Date)
        end=close.index.get_loc(event.Exit_Date)
        history=ret_panel.iloc[signal-59:signal+1]
        if len(history)!=60 or history.isna().any().any():raise ValueError('Missing historical covariance block')
        cov=history.cov().to_numpy()*5+np.eye(len(close.columns))*1e-7
        ma=pred_panels['MA60_Pred_5D'].loc[event.Signal_Date].to_numpy()
        pca=pred_panels['PCA_Ridge_Pred_5D'].loc[event.Signal_Date].to_numpy()
        if not np.isfinite(ma).all() or not np.isfinite(pca).all():raise ValueError('Missing feature-based forecast at rebalance')
        w1,s1=constrained_weights(ma,cov,sectors)
        w2,s2=constrained_weights(pca,cov,sectors)
        w3,s3=sharpe_diversified(pca,cov,sectors)
        for name,weights,status in [(names[0],w1,s1),(names[1],w2,s2),(names[2],w3,s3)]:
            events[name].append(RebalanceEvent(signal,ex,end,weights,status))
        if include_sparse:
            selection=topk_diversified_universe(pca,sectors,10)
            w4_part,s4=sharpe_diversified(pca[selection],cov[np.ix_(selection,selection)],sectors[selection])
            w4=np.zeros(len(pca));w4[selection]=w4_part
            events[names[3]].append(RebalanceEvent(signal,ex,end,w4,'top10:'+s4))
    returns={};stats=[];rows=[];weight_rows=[]
    for name,evs in events.items():
        r,rebal,weights=simulate_schedule(close,evs,cost_bps)
        returns[name]=r
        perf=performance(r.to_numpy(),cost_bps)
        factors=[]
        for one in evs:
            factors.append(weight_diversification(one.weights,sectors))
        stats.append({'Strategy':name,**perf,
                      'mean_effective_holdings':float(np.mean([x['effective_holdings'] for x in factors])),
                      'min_effective_holdings':float(np.min([x['effective_holdings'] for x in factors])),
                      'max_target_sector_pct':float(100*np.max([x['top_sector_pct']/100 for x in factors])),
                      'max_target_stock_pct':float(100*max(float(e.weights.max()) for e in evs)),
                      'rebalance_count':len(evs),
                      'fallback_count':sum('FALLBACK' in e.solver_status for e in evs)})
        for row in rebal:rows.append({'Strategy':name,**row})
        for row in weights:weight_rows.append({'Strategy':name,**row})
    baseline=pd.read_csv(project/'outputs/m6_daily_net_returns.csv',index_col='Date',parse_dates=True)
    if not all(len(r)==len(baseline) and r.index.equals(baseline.index) for r in returns.values()):
        raise AssertionError('Backtest comparison has mismatched dates; comparisons invalid')
    for name in ['Equal weight','Markowitz (historical)','ML-optimized']:
        perf=performance(baseline[name].to_numpy(),cost_bps)
        stats.append({'Strategy':name,**perf,'mean_effective_holdings':np.nan,
                      'min_effective_holdings':np.nan,'max_target_sector_pct':np.nan,
                      'max_target_stock_pct':np.nan,'rebalance_count':len(benchmarks),'fallback_count':np.nan})
    merged=baseline.copy()
    for k,r in returns.items():merged[k]=r
    merged.to_csv(output/'github_methods_all_daily_returns.csv',index_label='Date')
    pd.DataFrame(stats).to_csv(output/'github_methods_portfolio_summary.csv',index=False)
    pd.DataFrame(rows).to_csv(output/'github_methods_rebalance_log.csv',index=False)
    pd.DataFrame(weight_rows).to_csv(output/'github_methods_weights.csv',index=False)
    config.update({'strategies':names, 'benchmark_strategies':['Equal weight','Markowitz (historical)','ML-optimized'],
      'stock_cap':0.20,'sector_cap':0.30,'min_effective_holdings':8,'topk':10,
      'signal_clock':'close t', 'execution_clock':'close t+1', 'exit_clock':'close t+6',
      'trading_cost_bps':cost_bps,'cost_model':'self-financing, actual traded gross notional; initial buy and final exit paid',
      'strategy_selection':'No champion selected on test returns; results are retrospective research.',
      'L1_caution':'With long-only sum(w)=1, L1 norm is exactly 1; portfolio sparsity is implemented by explicit top-k selection, not L1.'})
    (output/'github_methods_design.json').write_text(json.dumps(config,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    summary=pd.DataFrame(stats).sort_values('total_return',ascending=False)
    fig,ax=plt.subplots(figsize=(11,5.5))
    ax.barh(summary.Strategy,100*summary.total_return)
    ax.invert_yaxis();ax.set_xlabel('Total net backtest return (%)')
    ax.set_title('NovaFin: reference ideas tested under identical execution costs')
    fig.tight_layout();fig.savefig(output/'github_methods_strategy_comparison.png',dpi=150);plt.close(fig)
    print('FORECAST VALIDATION:')
    print(forecast_stats[forecast_stats.Partition=='validation'].to_string(index=False))
    print('\nPORTFOLIO PERFORMANCE (retrospective synthetic test):')
    print(pd.DataFrame(stats)[['Strategy','total_return','sharpe_rf0','mean_effective_holdings','max_target_sector_pct']].to_string(index=False))
    print('Saved:',output)
    return forecast_stats,pd.DataFrame(stats)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--project',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--no-sparse',action='store_true')
    args=ap.parse_args()
    run(args.project,args.output,include_sparse=not args.no_sparse)
