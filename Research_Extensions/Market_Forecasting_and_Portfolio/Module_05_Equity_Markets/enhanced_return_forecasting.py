"""NovaFin Modules 5 + 6: enhanced, leakage-aware return forecasting study.

Research extension, December 2026.  Run from the extracted GroupX_Code directory:
  python Module_05_Equity_Markets/enhanced_return_forecasting.py --project .

WHY RETURNS, NOT PRICES? Portfolio weights need comparable expected percentage
returns; high nominal price does not imply high return. Labels cover the executable
close t+1 through close t+6. Features are known at the close of signal t.

All model/policy choices use training and validation only. Test data have been
examined in earlier capstone work; this is a retrospective challenge, NOT a new
independent holdout. Source OHLC and shared macro columns are invalid and excluded.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from functools import partial
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib

SEED=2026
HORIZON=6
STOCK_CAP=.20
SECTOR_CAP=.30
MIN_EFFECTIVE=8.
COST_BPS=10.
CATS=['Ticker','Sector']
NUMS=['ret_1','ret_3','ret_5','ret_10','ret_20','ret_60','lagged_5d_return',
      'vol_10','vol_20','vol_60','downside_vol_20','rsi_14',
      'price_to_sma10','price_to_sma20','price_to_sma60',
      'log_volume','volume_z20','volume_change_5d',
      'sector_relative_20d','sector_relative_5d','market_momentum_20d',
      'cross_sectional_momentum_rank','cross_sectional_vol_rank']
FEATURES=CATS+NUMS


def prepare_features(input_file:Path):
    """Only source Close/Volume/Ticker/Sector/Date; group-specific past data."""
    df=pd.read_csv(input_file)
    need={'Ticker','Date','Close','Volume','Sector'}
    if need.difference(df.columns):raise ValueError(f'Missing columns {need.difference(df.columns)}')
    df['Date']=pd.to_datetime(df.Date)
    if df.duplicated(['Ticker','Date']).any():raise ValueError('Duplicated ticker-date observations')
    if not np.isfinite(df[['Close','Volume']].to_numpy()).all():raise ValueError('Missing price/volume')
    if (df.Close<=0).any() or (df.Volume<0).any():raise ValueError('Invalid price/volume')
    if (df.groupby('Ticker').Sector.nunique()!=1).any():raise ValueError('Sector mapping is inconsistent')
    df=df.sort_values(['Ticker','Date']).reset_index(drop=True)
    close=df.pivot(index='Date',columns='Ticker',values='Close').sort_index()
    if close.isna().any().any():raise ValueError('Incomplete stock panel; do not silently pad missing sessions')
    g=df.groupby('Ticker',sort=False)
    for k in (1,3,5,10,20,60):
        df[f'ret_{k}']=g.Close.pct_change(k,fill_method=None)
    df['lagged_5d_return']=df.groupby('Ticker').ret_5.shift(1)
    for k in (10,20,60):
        df[f'vol_{k}']=df.groupby('Ticker').ret_1.transform(lambda x:x.rolling(k).std())
        df[f'price_to_sma{k}']=df.Close/g.Close.transform(lambda x:x.rolling(k).mean())-1.
    neg=df.ret_1.clip(upper=0)
    df['downside_vol_20']=neg.groupby(df.Ticker).transform(lambda x:(x*x).rolling(20).mean().pow(.5))
    ch=df.groupby('Ticker').Close.diff()
    gain=ch.clip(lower=0).groupby(df.Ticker).transform(lambda s:s.ewm(alpha=1/14,adjust=False,min_periods=14).mean())
    loss=(-ch.clip(upper=0)).groupby(df.Ticker).transform(lambda s:s.ewm(alpha=1/14,adjust=False,min_periods=14).mean())
    df['rsi_14']=100*gain/(gain+loss).replace(0,np.nan)
    df['log_volume']=np.log1p(df.Volume)
    roll_mean=df.groupby('Ticker').log_volume.transform(lambda x:x.rolling(20).mean())
    roll_std=df.groupby('Ticker').log_volume.transform(lambda x:x.rolling(20).std())
    df['volume_z20']=(df.log_volume-roll_mean)/roll_std.replace(0,np.nan)
    df['volume_change_5d']=df.groupby('Ticker').log_volume.diff(5)
    for k in (5,20):
        sector_mean=df.groupby(['Date','Sector'])[f'ret_{k}'].transform('mean')
        df[f'sector_relative_{k}d']=df[f'ret_{k}']-sector_mean
    df['market_momentum_20d']=df.groupby('Date').ret_20.transform('mean')
    # Ranks are calculated from stocks observable at each signal date, never future labels.
    df['cross_sectional_momentum_rank']=df.groupby('Date').ret_20.rank(pct=True)
    df['cross_sectional_vol_rank']=df.groupby('Date').vol_20.rank(pct=True)
    df['Target_5D']=g.Close.transform(lambda x:x.shift(-HORIZON)/x.shift(-1)-1)
    df['Execution_Date']=g.Date.shift(-1)
    df['Target_End_Date']=g.Date.shift(-HORIZON)
    return df,close


def split_indices(df,close,purge_fn):
    partitions=purge_fn(close.index.to_numpy(),label_end_offset=HORIZON)
    valid=df[FEATURES+['Target_5D']].notna().all(axis=1)
    ids={k:np.flatnonzero(valid & df.Date.isin(partitions[k])) for k in ('train','validation','test')}
    for k in ids:
        if len(ids[k])<100:raise ValueError('Too few eligible rows after feature lags')
    if not df.iloc[ids['train']].Target_End_Date.max()<df.iloc[ids['validation']].Date.min():
        raise AssertionError('Training labels overlap validation feature dates')
    if not df.iloc[ids['validation']].Target_End_Date.max()<df.iloc[ids['test']].Date.min():
        raise AssertionError('Validation labels overlap test feature dates')
    return partitions,ids


def model_candidates(include_xgb=True):
    numpipe=Pipeline([('median',SimpleImputer(strategy='median')),('scale',StandardScaler())])
    treepipe=Pipeline([('median',SimpleImputer(strategy='median'))])
    cats=OneHotEncoder(handle_unknown='ignore',sparse_output=False)
    linear=ColumnTransformer([('num',numpipe,NUMS),('cat',cats,CATS)],sparse_threshold=0)
    tree=ColumnTransformer([('num',treepipe,NUMS),('cat',cats,CATS)],sparse_threshold=0)
    candidates={
      'Ridge engineered':Pipeline([('features',linear),('reg',Ridge(alpha=150.))]),
      'ElasticNet engineered':Pipeline([('features',linear),('reg',ElasticNet(alpha=.00015,l1_ratio=.3,max_iter=1500,random_state=SEED))]),
      'HistGradientBoost engineered':Pipeline([('features',tree),('reg',HistGradientBoostingRegressor(
         max_iter=120,learning_rate=.035,max_leaf_nodes=12,min_samples_leaf=55,l2_regularization=10.,random_state=SEED))]),
      'RandomForest engineered':Pipeline([('features',tree),('reg',RandomForestRegressor(
         n_estimators=90,max_depth=7,min_samples_leaf=35,max_features=.75,n_jobs=2,random_state=SEED))])}
    if include_xgb:
        try:
            from xgboost import XGBRegressor
            candidates['XGBoost engineered']=Pipeline([('features',tree),('reg',XGBRegressor(
               n_estimators=160,max_depth=3,learning_rate=.035,subsample=.85,colsample_bytree=.8,
               min_child_weight=35,reg_lambda=15.,objective='reg:squarederror',tree_method='hist',
               n_jobs=2,random_state=SEED))])
        except ImportError:
            pass
    return candidates


def metrics(frame,pred):
    true=frame.Target_5D.to_numpy(dtype=float);pred=np.asarray(pred,float)
    if len(pred)!=len(true) or not np.isfinite(pred).all():raise ValueError('Invalid model predictions')
    date_metrics=[]; top_bottom=[]
    for date,indices in frame.groupby('Date',sort=True).indices.items():
        ix=np.asarray(indices)
        if len(ix)<6:continue
        current=pred[ix];actual=true[ix]
        if np.std(current)>1e-12 and np.std(actual)>1e-12:
            ic=float(pd.Series(current).corr(pd.Series(actual),method='spearman'))
            if np.isfinite(ic):date_metrics.append(ic)
        rank=np.argsort(-current,kind='stable')
        top_bottom.append(float(actual[rank[:3]].mean()-actual[rank[-3:]].mean()))
    return dict(mae=float(mean_absolute_error(true,pred)),rmse=float(np.sqrt(mean_squared_error(true,pred))),
                directional_accuracy=float(np.mean((true>0)==(pred>0))),
                rank_ic=float(np.mean(date_metrics)) if date_metrics else None,
                top3_minus_bottom3=float(np.mean(top_bottom)) if top_bottom else None,
                rows=int(len(true)),dates=int(frame.Date.nunique()))


def internal_walkforward(df,eligible_train_dates,candidates,fold_count=2):
    """Anchored folds inside TRAIN only; gap prevents label overlap."""
    d=np.sort(np.unique(eligible_train_dates));n=len(d)
    fold_rows=[]
    # folds use about 55%/70% anchors and ~12% following as forward evaluation.
    for fold_no,rel in enumerate(np.linspace(.53,.70,fold_count),1):
        a=int(rel*n);b=min(n,a+int(.12*n))
        trdates=set(d[:a-HORIZON]);vdates=set(d[a:b])
        tr=df[FEATURES+['Target_5D']].notna().all(axis=1)&df.Date.isin(trdates)
        va=df[FEATURES+['Target_5D']].notna().all(axis=1)&df.Date.isin(vdates)
        if tr.sum()<250 or va.sum()<150:raise ValueError('Walk-forward fold too small')
        if df.loc[tr,'Target_End_Date'].max() >= df.loc[va,'Date'].min():raise AssertionError('Fold leakage')
        for name,model in candidates.items():
            model.fit(df.loc[tr,FEATURES],df.loc[tr,'Target_5D'])
            pp=model.predict(df.loc[va,FEATURES])
            fold_rows.append({'fold':fold_no,'candidate':name,
                'train_last':str(df.loc[tr,'Date'].max().date()),'valid_first':str(df.loc[va,'Date'].min().date()),
                **metrics(df.loc[va],pp)})
    return pd.DataFrame(fold_rows)


def model_ranking(validation:pd.DataFrame,constant_mae:float)->tuple[str,str,bool]:
    """Choose a ranking challenger on VALIDATION ONLY, never on test returns."""
    eligible=validation[validation.mae<=constant_mae*1.05].copy()
    if eligible.empty:eligible=validation.copy()
    eligible['rank_ic_sort']=eligible.rank_ic.fillna(-1)
    eligible=eligible.sort_values(['rank_ic_sort','mae'],ascending=[False,True])
    ranking=str(eligible.iloc[0]['candidate'])
    mae_champ=str(validation.sort_values(['mae','candidate']).iloc[0]['candidate'])
    row=validation.set_index('candidate').loc[ranking]
    # Gate is conservative and illustrative: a positive IC and top/bottom spread,
    # AND MAE no worse than the constant mean. Models without both do not earn
    # an investment recommendation merely for being more complicated.
    gate=bool(row.rank_ic>.03 and row.top3_minus_bottom3>0 and row.mae<constant_mae)
    return ranking,mae_champ,gate


def strategy_backtest(project,close,df,chosen_model,output):
    sys.path.insert(0,str(project/'src'))
    sys.path.insert(0,str(project/'Module_06_Portfolio_Optimization'))
    from market_modules import RebalanceEvent,simulate_schedule,performance
    from module6_diversification_audit import constrained_weights,weight_diversification
    from github_portfolio_methods import sharpe_diversified
    original=pd.read_csv(project/'outputs/m6_rebalance_portfolios.csv',parse_dates=['Signal_Date','Execution_Date','Exit_Date'])
    schedule_ref=original[original.Strategy=='Equal weight']
    if len(schedule_ref)!=58:raise ValueError(f'Expected 58 rebalance dates; saw {len(schedule_ref)}')
    panel=df.pivot(index='Date',columns='Ticker',values='Enhanced_Prediction').reindex(columns=close.columns)
    sectors=df.drop_duplicates('Ticker').set_index('Ticker').Sector.reindex(close.columns).to_numpy()
    ret=close.pct_change(fill_method=None)
    strategies={'Enhanced forecast + diversified MV':[],
                'Enhanced forecast + diversified Sharpe':[],
                'Historical mean + diversified Sharpe':[],
                'Sector neutral (no ML)':[]}
    for row in schedule_ref.itertuples():
        signal=int(close.index.get_loc(row.Signal_Date));ex=int(close.index.get_loc(row.Execution_Date));end=int(close.index.get_loc(row.Exit_Date))
        history=ret.iloc[signal-59:signal+1]
        mu=panel.iloc[signal].to_numpy(dtype=float)
        if len(history)!=60 or not np.isfinite(history.to_numpy()).all() or not np.isfinite(mu).all():
            raise ValueError('Missing forecast or covariance on scheduled rebalance')
        cov=history.cov().to_numpy()*5+np.eye(len(mu))*1e-7
        w_mv,s_mv=constrained_weights(mu,cov,sectors,stock_cap=STOCK_CAP,sector_cap=SECTOR_CAP,min_effective=MIN_EFFECTIVE)
        w_sh,s_sh=sharpe_diversified(mu,cov,sectors,cap=STOCK_CAP,sector_cap=SECTOR_CAP,min_effective=MIN_EFFECTIVE)
        hist_mu=history.mean().to_numpy()*5
        w_hist,s_hist=sharpe_diversified(hist_mu,cov,sectors,cap=STOCK_CAP,sector_cap=SECTOR_CAP,min_effective=MIN_EFFECTIVE)
        uniq=np.unique(sectors)
        neutral=np.array([1/len(uniq)/(sectors==x).sum() for x in sectors])
        for name,w,status in [('Enhanced forecast + diversified MV',w_mv,s_mv),
                              ('Enhanced forecast + diversified Sharpe',w_sh,s_sh),
                              ('Historical mean + diversified Sharpe',w_hist,s_hist),
                              ('Sector neutral (no ML)',neutral,'fixed sector-neutral weights')]:
            strategies[name].append(RebalanceEvent(signal,ex,end,w,status))
    baseline=pd.read_csv(project/'outputs/m6_daily_net_returns.csv',index_col='Date',parse_dates=True)
    reference=[c for c in ['Equal weight','Markowitz (historical)','ML-optimized'] if c in baseline]
    metrics_rows=[{'Strategy':name,**performance(baseline[name].to_numpy(),COST_BPS),'new_experiment':False}
                    for name in reference]
    combined=baseline[reference].copy()
    weights=[]; rebalances=[]
    for name,events in strategies.items():
        daily,reb,wei=simulate_schedule(close,events,COST_BPS)
        if not daily.index.equals(combined.index):raise AssertionError('Unequal comparison dates')
        combined[name]=daily
        stats=[weight_diversification(ev.weights,sectors) for ev in events]
        metrics_rows.append({'Strategy':name,**performance(daily.to_numpy(),COST_BPS),
            'new_experiment':True,'mean_effective_holdings':float(np.mean([s['effective_holdings'] for s in stats])),
            'max_sector_weight':float(np.max([s['top_sector_pct'] for s in stats])/100),
            'max_stock_weight':float(np.max([s['top_name_pct'] for s in stats])/100),
            'solver_fallbacks':int(sum('FALLBACK' in ev.solver_status.upper() for ev in events))})
        for one in reb:rebalances.append({'Strategy':name,**one})
        for one in wei:weights.append({'Strategy':name,**one})
    combined.to_csv(output/'m6_enhanced_daily_returns.csv',index_label='Date')
    pd.DataFrame(metrics_rows).to_csv(output/'m6_enhanced_strategy_comparison.csv',index=False)
    pd.DataFrame(rebalances).to_csv(output/'m6_enhanced_rebalances.csv',index=False)
    pd.DataFrame(weights).to_csv(output/'m6_enhanced_portfolio_weights.csv',index=False)
    return pd.DataFrame(metrics_rows),combined


def run(project:Path,output:Path,include_xgb:bool=True,walkforward:bool=True):
    project=Path(project).resolve();output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(project/'src'))
    from market_modules import purge_split_dates,market_quality
    df,close=prepare_features(project/'data/nova_market_data.csv')
    split,ids=split_indices(df,close,purge_split_dates)
    baseline=float(df.iloc[ids['train']].Target_5D.mean())
    candidates=model_candidates(include_xgb=include_xgb)
    wf=pd.DataFrame()
    if walkforward:
        wf=internal_walkforward(df,split['train'],model_candidates(include_xgb=include_xgb))
        wf.to_csv(output/'m5_internal_walkforward.csv',index=False)
    validation=[];test=[];predictions=[];fitted={}
    for name,m in candidates.items():
        m.fit(df.iloc[ids['train']][FEATURES],df.iloc[ids['train']].Target_5D)
        fitted[name]=m
        valpred=m.predict(df.iloc[ids['validation']][FEATURES]); testpred=m.predict(df.iloc[ids['test']][FEATURES])
        validation.append({'candidate':name,**metrics(df.iloc[ids['validation']],valpred)})
        test.append({'candidate':name,**metrics(df.iloc[ids['test']],testpred)})
        print('EVALUATED:',name, 'val MAE',round(validation[-1]['mae'],5),'val IC',validation[-1]['rank_ic'],flush=True)
    for label,ix in [('validation',ids['validation']),('test',ids['test'])]:
        for name,pred in [('Training mean',np.full(len(ix),baseline)),('Zero forecast',np.zeros(len(ix)) )]:
            metrics_rec={'candidate':name,**metrics(df.iloc[ix],pred)}
            (validation if label=='validation' else test).append(metrics_rec)
    vs=pd.DataFrame(validation);ts=pd.DataFrame(test)
    vs['Partition']='validation';ts['Partition']='test'
    pd.concat([vs,ts]).to_csv(output/'m5_enhanced_model_comparison.csv',index=False)
    ranking,lowest_mae,pass_gate=model_ranking(vs[vs.candidate.isin(candidates)],
        float(vs.loc[vs.candidate=='Training mean','mae'].iloc[0]))
    chosen=fitted[ranking]
    # The test evaluation is computed after the selection is frozen.
    df['Enhanced_Prediction']=np.nan
    usable=df[FEATURES].notna().all(axis=1)
    df.loc[usable,'Enhanced_Prediction']=chosen.predict(df.loc[usable,FEATURES])
    joblib.dump(chosen,output/'m5_selected_ranking_model.joblib')
    export=df.iloc[np.r_[ids['validation'],ids['test']]][['Date','Ticker','Sector','Close','Execution_Date',
                 'Target_End_Date','Target_5D','Enhanced_Prediction']].copy()
    export['Partition']=np.where(export.Date.isin(split['validation']),'validation','test')
    export.to_csv(output/'m5_enhanced_predictions.csv',index=False)
    portfolios,daily=strategy_backtest(project,close,df,chosen,output)
    quality=market_quality(pd.read_csv(project/'data/nova_market_data.csv'))
    config={'selected_ranking_model':ranking,'selected_forecast_mae_champion':lowest_mae,
      'baseline_training_mean':baseline,'model_passes_research_eligibility_gate':pass_gate,
      'gate':'Validation rank IC > 0.03, top3 minus bottom3 > 0, and MAE better than training mean (illustrative, not significance-tested)',
      'feature_fields':FEATURES,'feature_source_fields':['Ticker','Date','Close','Volume','Sector'],
      'target':'Close(t+6)/Close(t+1)-1 at close of signal date t',
      'train_last':str(df.iloc[ids['train']].Date.max().date()),
      'validation_first':str(df.iloc[ids['validation']].Date.min().date()),
      'test_first':str(df.iloc[ids['test']].Date.min().date()),
      'split_row_counts':{name:int(len(idx)) for name,idx in ids.items()},
      'model_policy':'Frozen on validation metrics; no selection by observed test returns',
      'covariance_window_sessions':60,'covariance_horizon_sessions':5,
      'cost_bps':COST_BPS,'diversification':{'stock_cap':STOCK_CAP,'sector_cap':SECTOR_CAP,'min_effective_holdings':MIN_EFFECTIVE},
      'research_only':True,'test_has_been_inspected_in_previous_project':True,
      'model_may_not_be_deployed':not pass_gate,
      'source_quality':quality,
      'candidate_models':list(candidates),
      'data_limitations':'More than half of source OHLC rows inconsistent, and shared market fields vary across tickers on same date. Close-only research; cannot claim tradable alpha.'}
    (output/'m5_m6_upgrade_design.json').write_text(json.dumps(config,indent=2,default=str))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.4))
    m=vs.sort_values('mae');axes[0].barh(m.candidate,100*m.mae);axes[0].invert_yaxis();axes[0].set_xlabel('Validation MAE (% future return)');axes[0].set_title('Forecast error (lower is better)')
    p=portfolios.sort_values('total_return');axes[1].barh(p.Strategy,100*p.total_return);axes[1].set_xlabel('Net cumulative test return (%)');axes[1].set_title('Portfolio performance (same costs)')
    fig.tight_layout();fig.savefig(output/'m5_m6_upgrade_comparison.png',dpi=160);plt.close(fig)
    print('\nSELECTION:',ranking,'MAE champion:',lowest_mae,'Eligibility gate:',pass_gate)
    print('\nTEST FORECASTS:');print(ts[['candidate','mae','rank_ic','top3_minus_bottom3']].to_string(index=False))
    print('\nPORTFOLIO:');print(portfolios[['Strategy','total_return','sharpe_rf0','max_drawdown']].to_string(index=False))
    print('Saved',output)
    return vs,ts,portfolios

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--project',type=Path,default=Path(__file__).resolve().parents[1]);
    ap.add_argument('--output',type=Path,default=None)
    ap.add_argument('--no-xgboost',action='store_true',help='Run without optional xgboost dependency')
    ap.add_argument('--no-walkforward',action='store_true',help='Skip anchored training-only diagnostic folds')
    args=ap.parse_args()
    output=args.output or args.project/'Module_05_Equity_Markets'/'forecast_upgrade_outputs'
    run(args.project,output,include_xgb=not args.no_xgboost,walkforward=not args.no_walkforward)
