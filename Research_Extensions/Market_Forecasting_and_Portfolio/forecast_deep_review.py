"""Rank-aware NovaFin forecasting follow-up; retrospective research only.
Run with --project path/to/GroupX_Code (latest forecasting upgrade)."""
import argparse, sys, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from scipy.stats import rankdata
from xgboost import XGBRanker

def center(v,f):
    z=pd.Series(np.asarray(v),index=f.index)
    return (z-z.groupby(f.Date).transform('mean')).to_numpy()
def rankscore(v,f):
    z=pd.Series(np.asarray(v),index=f.index).groupby(f.Date).rank(pct=True)
    return center(z,f)
def fit_ridge(tr,nums):
    m=Pipeline([('transform',ColumnTransformer([('numeric',StandardScaler(),nums),('category',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['Ticker','Sector'])])),('reg',Ridge(alpha=300))]);m.fit(tr,center(tr.Target_5D,tr));return m
def fit_ranker(tr,nums):
    tr=tr.sort_values(['Date','Ticker']);y=tr.groupby('Date').Target_5D.rank(method='min').astype(int)-1
    m=XGBRanker(objective='rank:pairwise',n_estimators=80,max_depth=2,learning_rate=.04,min_child_weight=20,reg_lambda=15,subsample=.85,colsample_bytree=.85,tree_method='hist',n_jobs=2,random_state=42)
    m.fit(tr[nums],y,group=tr.groupby('Date',sort=True).size().to_numpy(),verbose=False);return m
def assess(f,p):
    y=f.Target_5D.to_numpy();p=np.asarray(p);ic=[];spread=[]
    for ix in f.groupby('Date',sort=True).indices.values():
        a=y[ix];s=p[ix]
        if np.ptp(s)<1e-12:continue
        ic.append(np.corrcoef(rankdata(a),rankdata(s))[0,1]);top=np.zeros(len(a));bottom=top.copy()
        for v in np.unique(s):
            mask=s==v;top[mask]=np.clip((3-(s>v).sum())/mask.sum(),0,1);bottom[mask]=np.clip((3-(s<v).sum())/mask.sum(),0,1)
        spread.append((top@a-bottom@a)/3)
    return dict(MAE=np.mean(abs(y-p)),RMSE=np.sqrt(np.mean((y-p)**2)),Rank_IC=np.mean(ic) if ic else np.nan,Top3_minus_bottom3=np.mean(spread) if spread else np.nan,Direction_accuracy=np.mean((y>0)==(p>0)))
def adaptive(eligible,f,nums):
    output=pd.DataFrame(index=f.index,columns=['Relative Ridge adaptive','Ticker mean adaptive'],dtype=float);logs=[];dates=sorted(f.Date.unique())
    for i in range(0,len(dates),21):
        d=pd.Timestamp(dates[i]);tr=eligible[eligible.Target_End_Date<d];tr=tr[tr.Date.isin(sorted(tr.Date.unique())[-504:])];assert tr.Target_End_Date.max()<d
        q=f[f.Date.isin(dates[i:i+21])];base=tr.Target_5D.mean();m=fit_ridge(tr,nums);output.loc[q.index,'Relative Ridge adaptive']=base+center(m.predict(q),q)
        stats=tr.groupby('Ticker').Target_5D.agg(['sum','count']);mu=(stats['sum']+50*base)/(stats['count']+50);output.loc[q.index,'Ticker mean adaptive']=q.Ticker.map(mu).to_numpy()
        logs.append(dict(refit_date=d,last_label_end=tr.Target_End_Date.max(),train_first=tr.Date.min(),train_rows=len(tr),predicted_dates=q.Date.nunique()))
    return output,logs

def run(project,out):
    out.mkdir(parents=True,exist_ok=True)
    sys.path[:0]=[str(project/'src'),str(project/'Module_05_Equity_Markets'),str(project/'Module_06_Portfolio_Optimization')]
    import enhanced_return_forecasting as old
    from market_modules import purge_split_dates,RebalanceEvent,simulate_schedule,performance
    from github_portfolio_methods import sharpe_diversified
    f,close=old.prepare_features(project/'data/nova_market_data.csv');split,ids=old.split_indices(f,close,purge_split_dates)
    nums=list(old.NUMS)
    for c in old.NUMS:
        x='xs_'+c;f[x]=f.groupby('Date')[c].rank(pct=True)-.5;nums.append(x)
    eligible=f.dropna(subset=nums+['Target_5D']);tr,va,te=[f.iloc[ids[k]].copy() for k in ['train','validation','test']];base=tr.Target_5D.mean()
    cal_start=pd.Timestamp(sorted(tr.Date.unique())[-126]);cal=tr[tr.Date>=cal_start];initial=tr[tr.Target_End_Date<cal_start];assert initial.Target_End_Date.max()<cal.Date.min()
    r0=fit_ranker(initial,nums);s=rankscore(r0.predict(cal[nums]),cal);y=center(cal.Target_5D,cal);slope=max(0.,float(s@y/(s@s))) if s@s else 0.
    print('Ranker calibration slope',slope,flush=True)
    ranker=fit_ranker(tr,nums);rr=fit_ridge(tr,nums);previous=old.model_candidates(False)['Ridge engineered'];previous.fit(tr[old.FEATURES],tr.Target_5D)
    rows=[];logs=[];pred={};raw_rank=[]
    for part,q in [('validation',va),('test',te)]:
        p=pd.DataFrame({'Training mean':base,'Previous engineered Ridge':previous.predict(q[old.FEATURES]),'Relative Ridge fixed':base+center(rr.predict(q),q),'Pairwise XGBoost ranker':base+slope*rankscore(ranker.predict(q[nums]),q)},index=q.index)
        ad,l=adaptive(eligible,q,nums);logs.extend(l);p=pd.concat([p,ad],axis=1);p['Rank ensemble']=.5*(p['Relative Ridge fixed']+p['Pairwise XGBoost ranker'])
        for c in p:rows.append(dict(Partition=part,Method=c,**assess(q,p[c])))
        pred[part]=p
        rank_diagnostic=assess(q,ranker.predict(q[nums]));raw_rank.append(dict(Partition=part,Rank_IC=rank_diagnostic['Rank_IC'],Top3_minus_bottom3=rank_diagnostic['Top3_minus_bottom3']))
        print(part,pd.DataFrame(rows).query('Partition==@part')[['Method','MAE','Rank_IC','Top3_minus_bottom3']].to_string(index=False),flush=True)
    comp=pd.DataFrame(rows);comp.to_csv(out/'forecast_comparison.csv',index=False);pd.DataFrame(raw_rank).to_csv(out/'raw_ranker_diagnostics.csv',index=False);pd.DataFrame(logs).to_csv(out/'refit_audit.csv',index=False)
    v=comp.query("Partition=='validation'");c=v[~v.Method.isin(['Training mean','Previous engineered Ridge','Ticker mean adaptive'])];good=c[(c.MAE<=1.01*v[v.Method=='Training mean'].MAE.iloc[0])&(c.Top3_minus_bottom3>0)];selected=(good if len(good) else c).sort_values(['Rank_IC','MAE'],ascending=[False,True]).Method.iloc[0]
    pp=pd.concat([te[['Date','Ticker','Sector','Target_5D','Target_End_Date']],pred['test']],axis=1);pp.to_csv(out/'test_predictions.csv',index=False)
    print('Selected:',selected,flush=True)
    schedule=pd.read_csv(project/'outputs/m6_rebalance_portfolios.csv',parse_dates=['Signal_Date','Execution_Date','Exit_Date']).query("Strategy=='Equal weight'")
    panel=pp.pivot(index='Date',columns='Ticker',values=selected).reindex(columns=close.columns);sec=f.drop_duplicates('Ticker').set_index('Ticker').Sector.reindex(close.columns).to_numpy();neutral=np.array([1/len(np.unique(sec))/(sec==s).sum() for s in sec]);ret=close.pct_change(fill_method=None)
    events={'Rank-aware constrained Sharpe':[],'Rank-aware 25% tilt':[]}
    for row in schedule.itertuples():
        t=close.index.get_loc(row.Signal_Date);e=close.index.get_loc(row.Execution_Date);x=close.index.get_loc(row.Exit_Date);cov=ret.iloc[t-59:t+1].cov().to_numpy()*5+np.eye(len(sec))*1e-7;w,status=sharpe_diversified(panel.loc[row.Signal_Date].to_numpy(),cov,sec,cap=.2,sector_cap=.3,min_effective=8.)
        events['Rank-aware constrained Sharpe'].append(RebalanceEvent(t,e,x,w,status));events['Rank-aware 25% tilt'].append(RebalanceEvent(t,e,x,.25*w+.75*neutral,'FIXED_TILT'))
    prev=project/'Module_05_Equity_Markets/forecast_upgrade_outputs';daily=pd.read_csv(prev/'m6_enhanced_daily_returns.csv',index_col='Date',parse_dates=True);summ=pd.read_csv(prev/'m6_enhanced_strategy_comparison.csv');new=[];weights=[]
    for name,ev in events.items():
        series,rb,wr=simulate_schedule(close,ev,10);assert series.index.equals(daily.index);daily[name]=series;new.append(dict(Strategy=name,**performance(series.to_numpy(),10),mean_effective_holdings=np.mean([1/(z.weights@z.weights) for z in ev]),max_stock_weight=max(z.weights.max() for z in ev),max_sector_weight=max(sum(z.weights[sec==s]) for z in ev for s in np.unique(sec))));weights.extend([dict(Strategy=name,**r) for r in wr])
    for name,ev in events.items():
        assert len(ev)==58
        for z in ev:
            w=z.weights
            assert abs(w.sum()-1)<1e-6 and w.min()>=-1e-6 and w.max()<=.20+1e-6
            assert max(sum(w[sec==s]) for s in np.unique(sec))<=.30+1e-6 and w@w<=.125+1e-6
    summ=pd.concat([summ,pd.DataFrame(new)],ignore_index=True);summ.to_csv(out/'portfolio_comparison.csv',index=False);daily.to_csv(out/'daily_returns.csv');pd.DataFrame(weights).to_csv(out/'weights.csv',index=False)
    ics=np.array([g[selected].corr(g.Target_5D,method='spearman') for _,g in pp.groupby('Date') if g[selected].nunique()>1]);rng=np.random.default_rng(42);n=len(ics);block=20;bs=[np.mean(ics[np.concatenate([(j+np.arange(block))%n for j in rng.integers(0,n,size=int(np.ceil(n/block)))])[:n]]) for _ in range(2000)] if n else []
    (out/'design.json').write_text(json.dumps(dict(selected=selected,ranker_calibration_slope=slope,calibration_start=str(cal_start),rolling_sessions=504,refit_interval=21,tilt=.25,IC_block_bootstrap_95_CI=list(np.quantile(bs,[.025,.975])) if bs else None,selection='highest validation IC among new ML models with positive spread and MAE within 1% of training mean; otherwise rank new models on validation IC',research_only=True,previous_holdout_seen=True),indent=2))
    print(summ[['Strategy','total_return','sharpe_rf0','max_drawdown']].to_string(index=False),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'outputs');a=p.parse_args();run(a.project.resolve(),a.output.resolve())
