"""NovaFin Modules 5/6: causal forecasting horizons, conditional risk, and cost-aware allocations.
Exploratory research on a repeatedly inspected synthetic holdout, not independent investment validation.
All selection rules fixed in this script; no strategy is selected on test performance.
"""
from pathlib import Path
import argparse, json, sys, warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import Ridge
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'Module_05_Equity_Markets'),str(ROOT/'Module_06_Portfolio_Optimization')]
from enhanced_return_forecasting import prepare_features, NUMS
from market_modules import RebalanceEvent, simulate_schedule, performance, rebalance_after_cost, market_quality
from forecast_deep_review import center, assess
from github_portfolio_methods import sharpe_diversified
HORIZONS=(5,10,20)
COST=0.001
STOCK=.20
SECTOR=.30
HHI=1/8
RISK=4.
EPS=1e-7


def dates_for(close):
    dates=close.index
    a,b=int(.65*len(dates)),int(.80*len(dates))
    return a,b,dates


def make_features(path):
    f,close=prepare_features(path)
    a,b,dates=dates_for(close)
    base=list(NUMS)
    for col in NUMS:
        c='xs_'+col; f[c]=f.groupby('Date')[col].rank(pct=True)-.5;base.append(c)
    # Equal-weight daily-close proxy, NOT the unverified Market_Return column.
    m=close.pct_change(fill_method=None).mean(axis=1)
    v=m.rolling(20).std(); trend=(1+m).rolling(20).apply(np.prod,raw=True)-1
    cutoff=float(v.iloc[:a].quantile(.75)) # initial-training features only
    reg=pd.Series(np.where(v>cutoff,'Volatile',np.where(trend>=0,'Uptrend','Downtrend')),index=dates)
    f['Regime']=f.Date.map(reg)
    f['market_proxy_vol20']=f.Date.map(v)
    f['market_proxy_trend20']=f.Date.map(trend)
    extra=['market_proxy_vol20','market_proxy_trend20']
    # Interactions let relative predictors behave differently in each regime.
    for name in ['Uptrend','Downtrend','Volatile']:
        for col in ['xs_ret_5','xs_ret_20','xs_ret_60','xs_vol_20','xs_volume_z20','xs_sector_relative_20d']:
            c=f'{name}_{col}'; f[c]=f[col]*(f.Regime==name);extra.append(c)
    g=f.groupby('Ticker',sort=False)
    for h in HORIZONS:
        f[f'y{h}']=g.Close.transform(lambda x:x.shift(-(h+1))/x.shift(-1)-1)
        f[f'end{h}']=g.Date.shift(-(h+1))
    return f,close,base,extra,reg,cutoff


def model_fit(tr,cols,y):
    model=Pipeline([('features',ColumnTransformer([('num',StandardScaler(),cols),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['Ticker','Sector'])])),('reg',Ridge(alpha=300.))])
    model.fit(tr,center(tr[y],tr));return model


def forecasts(f,close,base,extra):
    a,b,dates=dates_for(close)
    rows=[];logs=[]; panels={}; uncertainties={}
    metrics=[]; daily_ics=[]
    for h in HORIZONS:
        y=f'y{h}';end=f'end{h}';
        eligible=f.dropna(subset=base+extra+[y,end])
        train=eligible[eligible[end]<dates[a]]
        constant=float(train[y].mean())
        for regime_flag in [False,True]:
            name=f'{h}D '+('regime Ridge' if regime_flag else 'relative Ridge')
            cols=base+extra if regime_flag else base
            pcols=[]
            for partition,start,stop in [('validation',a,b-6),('test',b,len(dates)-6)]:
                # all dates needed for original five-session backtest; longer labels may be unobserved at the end.
                blockdates=dates[start:stop]
                q=f[f.Date.isin(blockdates)].copy();out=pd.Series(index=q.index,dtype=float)
                for i in range(0,len(blockdates),21):
                    d=blockdates[i];tr=eligible[eligible[end]<d]
                    tr=tr[tr.Date.isin(tr.Date.drop_duplicates().sort_values().tail(504))]
                    assert tr[end].max()<d
                    z=q[q.Date.isin(blockdates[i:i+21])]
                    model=model_fit(tr,cols,y)
                    out.loc[z.index]=tr[y].mean()+center(model.predict(z),z)
                    logs.append(dict(model=name,partition=partition,refit_date=d,last_label_end=tr[end].max(),train_rows=len(tr)))
                assert out.notna().all()
                z=q[['Date','Ticker','Sector','Regime',y,end]].rename(columns={y:'Actual',end:'Label_End'}).copy();z['Prediction']=out
                z['Constant']=constant;z['Horizon']=h;z['Model']=name;z['Partition']=partition
                rows.append(z)
                # common evaluation dates, ensuring all 20-day labels finish before split boundary.
                boundary=dates[b] if partition=='validation' else dates[-1]+pd.Timedelta(days=1)
                common_stop=b-21 if partition=='validation' else len(dates)-21
                ev=z[z.Date.isin(dates[start:common_stop]) & z.Actual.notna() & (z.Label_End<boundary)].copy()
                m=assess(ev.rename(columns={'Actual':'Target_5D'}),ev.Prediction)
                baseline=assess(ev.rename(columns={'Actual':'Target_5D'}),ev.Constant)
                metrics.append(dict(Model=name,Horizon=h,Partition=partition,Dates=ev.Date.nunique(),Rows=len(ev),Baseline_MAE=baseline['MAE'],MAE_ratio=m['MAE']/baseline['MAE'],**m))
                for gdate,g in ev.groupby('Date'):
                    daily_ics.append(dict(Model=name,Partition=partition,Date=gdate,Regime=g.Regime.iloc[0],IC=g.Actual.corr(g.Prediction,method='spearman')))
                panels[name,partition]=z.pivot(index='Date',columns='Ticker',values='Prediction').reindex(columns=close.columns)*(5/h)
                if partition=='validation':
                    # scale h-day residuals to five-day units for BL confidence; floor positive
                    err=((ev.Actual-ev.Prediction)*(5/h)).pow(2).groupby(ev.Ticker).mean().reindex(close.columns)
                    uncertainties[name]=np.maximum(err.to_numpy(),1e-7)
    tab=pd.DataFrame(metrics)
    val=tab.query("Partition=='validation'")
    gate=val[(val.Rank_IC>.03)&(val.Top3_minus_bottom3>0)&(val.MAE_ratio<=1.)]
    chosen=gate.sort_values(['Rank_IC','MAE_ratio'],ascending=[False,True]).Model.iloc[0] if len(gate) else '5D relative Ridge'
    # Also identify best validation ranking as a clearly labeled challenger, not a release decision.
    best=val.sort_values(['Rank_IC','MAE_ratio'],ascending=[False,True]).Model.iloc[0]
    return tab,pd.concat(rows,ignore_index=True),pd.DataFrame(logs),pd.DataFrame(daily_ics),panels,uncertainties,chosen,best,bool(len(gate))


def garch_variances(x,omega,alpha,beta):
    h0=max(float(np.mean(x*x)),1e-5)
    h,_=lfilter([1.],[1.,-beta],omega+alpha*x[:-1]**2,zi=[beta*h0])
    return np.r_[h0,h]


def fit_garch(x):
    # percent return units for numerical stability; zero mean, Gaussian QMLE.
    x=np.asarray(x)*100;v=max(float(np.mean(x*x)),1e-5)
    def nll(p):
        h=np.maximum(garch_variances(x,*p),1e-8)
        return .5*np.mean(np.log(h)+x*x/h)
    opt=minimize(nll,[v*.05,.05,.90],method='SLSQP',bounds=[(1e-6,max(v*2,1e-5)),(0,.98),(0,.995)],constraints=[{'type':'ineq','fun':lambda p:.995-p[1]-p[2]}],options={'maxiter':120,'ftol':1e-9})
    if not opt.success or not np.isfinite(opt.x).all() or opt.x[1]+opt.x[2]>.995001:
        return np.array([v,0.,0.]),'variance fallback'
    return opt.x,'GARCH'


def garch_forward(x,p):
    x=np.asarray(x)*100;omega,alpha,beta=p
    h=float(garch_variances(x,*p)[-1]); nxt=omega+alpha*x[-1]**2+beta*h
    path=[nxt]
    for i in range(5):path.append(omega+(alpha+beta)*path[-1])
    # t+1 is execution close; holding returns are t+2,...,t+6.
    return max(sum(path[1:])/10000,1e-9)


def risk_panels(close,signal_indices):
    ret=close.pct_change(fill_method=None);panels={}; logs=[]; volmetrics=[]
    params=None;last=-100
    for t in sorted(set(signal_indices)):
        hist=ret.iloc[t-59:t+1].to_numpy()
        samp=np.cov(hist,rowvar=False)*5+np.eye(close.shape[1])*1e-9
        lw=LedoitWolf().fit(hist);shr=lw.covariance_*5+np.eye(close.shape[1])*1e-9
        rolling=ret.iloc[max(1,t-503):t+1].to_numpy()
        if params is None or t-last>=21:
            params=[];last=t
            for j,ticker in enumerate(close.columns):
                p,status=fit_garch(rolling[:,j]);params.append(p)
                logs.append(dict(Refit_Date=close.index[t],Ticker=ticker,History_Start=ret.index[max(1,t-503)],History_End=close.index[t],Omega=p[0],Alpha=p[1],Beta=p[2],Status=status))
        diag=np.array([garch_forward(rolling[:,j],p) for j,p in enumerate(params)])
        corr=shr/np.sqrt(np.outer(np.diag(shr),np.diag(shr)))
        gcov=corr*np.sqrt(np.outer(diag,diag))+np.eye(len(diag))*1e-9
        panels[t]={'sample':samp,'shrinkage':shr,'GARCH+shrinkage':gcov}
        actual=(ret.iloc[t+2:t+7].to_numpy()**2).sum(axis=0)
        if t+6<len(close):
            for k,v in panels[t].items():
                pred=np.diag(v)
                for j,ticker in enumerate(close.columns):
                    volmetrics.append(dict(Signal_Date=close.index[t],Ticker=ticker,Method=k,Predicted_variance=pred[j],Realized_variance=actual[j],QLIKE=np.log(pred[j])+actual[j]/pred[j],Absolute_Error=abs(pred[j]-actual[j]),Shrinkage=lw.shrinkage_ if k!='sample' else 0))
    return panels,pd.DataFrame(logs),pd.DataFrame(volmetrics)


def sector_matrix(sectors):
    return np.array([(sectors==s).astype(float) for s in np.unique(sectors)])


def feasible(w,A,tol=1e-6):
    return np.isfinite(w).all() and abs(w.sum()-1)<=tol and w.min()>=-tol and w.max()<=STOCK+tol and (A@w).max()<=SECTOR+tol and w@w<=HHI+tol


def utility(w,mu,cov,pre,gamma):
    return float(mu@w-RISK*(w@cov@w)-gamma*COST*np.abs(w-pre).sum())


def optimize(mu,cov,pre,A,anchor,gamma):
    # Epigraph formulation of absolute trades: u>= +/- (w-pre); no nonsmooth finite differences.
    n=len(mu);z0=np.r_[anchor,np.abs(anchor-pre)]
    if feasible(pre,A):z0=np.r_[pre,np.zeros(n)]
    eye=np.eye(n);zero=np.zeros((len(A),n))
    def obj(z):
        w=z[:n]; return -100*(mu@w-RISK*(w@cov@w)-gamma*COST*z[n:].sum())
    def jac(z):return 100*np.r_[-mu+2*RISK*(cov@z[:n]),np.full(n,gamma*COST)]
    cons=[{'type':'eq','fun':lambda z:z[:n].sum()-1,'jac':lambda z:np.r_[np.ones(n),np.zeros(n)]},
          {'type':'ineq','fun':lambda z:SECTOR-A@z[:n],'jac':lambda z:np.c_[-A,zero]},
          {'type':'ineq','fun':lambda z:HHI-z[:n]@z[:n],'jac':lambda z:np.r_[-2*z[:n],np.zeros(n)]},
          {'type':'ineq','fun':lambda z:z[n:]-(z[:n]-pre),'jac':lambda z:np.c_[-eye,eye]},
          {'type':'ineq','fun':lambda z:z[n:]+(z[:n]-pre),'jac':lambda z:np.c_[eye,eye]}]
    res=minimize(obj,z0,jac=jac,bounds=[(0,STOCK)]*n+[(0,1)]*n,constraints=cons,method='SLSQP',options={'maxiter':150,'ftol':1e-10})
    w=np.asarray(res.x[:n]);w=np.clip(w,0,None);w=w/w.sum() if w.sum()>0 else anchor
    if not res.success or not feasible(w,A,2e-7):return (pre.copy() if feasible(pre,A) else anchor.copy()),'FALLBACK'
    return w,'OPTIMAL'


def bl_mean(mu,cov,anchor,omega):
    # Identity views on asset returns, proxy prior since actual market-cap weights unavailable.
    tau=.05;delta=2.5
    prior=delta*cov@anchor
    T=tau*cov
    # Posterior mean only; covariance left unchanged to isolate effect.
    return prior+T@np.linalg.solve(T+np.diag(omega),mu-prior)


def drift(w,close,start,end):
    g=w*(close.iloc[end].to_numpy()/close.iloc[start].to_numpy());return g/g.sum()


def backtest(close,schedule,pred,risk,sectors,kind='sample',gamma=1.,hurdle=0.,bl_omega=None,mode='mv',cost_bps=10.):
    A=sector_matrix(sectors);anchor=np.array([1/len(A)/(sectors==s).sum() for s in sectors]);assert feasible(anchor,A)
    events=[];audit=[];prev=None
    for t,e,x in schedule:
        holding_scale=(x-e)/5.
        raw=pred.loc[close.index[t]].to_numpy()*holding_scale;cov=risk[t][kind]*holding_scale;mu=raw if bl_omega is None else bl_mean(raw,cov,anchor,bl_omega*holding_scale**2)
        if prev is None:
            pre_signal=np.zeros(len(sectors));pre_exec=pre_signal.copy()
        else:
            pre_signal=drift(prev.weights,close,prev.execution_index,t)
            pre_exec=drift(prev.weights,close,prev.execution_index,e)
        if mode=='sharpe':
            w,status=sharpe_diversified(mu,cov,sectors);gain=np.nan;planned_turnover=np.abs(w-pre_signal).sum();signal_action=status
        else:
            w,status=optimize(mu,cov,pre_signal,A,anchor,gamma)
            gain=utility(w,mu,cov,pre_signal,gamma)-utility(pre_signal,mu,cov,pre_signal,gamma) if prev is not None else np.nan
            planned_turnover=np.abs(w-pre_signal).sum();signal_action=status
            if prev is not None and feasible(pre_signal,A) and gain<=hurdle+1e-10:
                # The decision uses only t. At execution, carrying the SAME shares is mechanical.
                signal_action='HOLD';planned_turnover=0.
                if feasible(pre_exec,A):w=pre_exec.copy();status='NO_TRADE'
                else:w=anchor.copy();status='RISK_ONLY_REPAIR'
        assert feasible(w,A,2e-6),(status,w)
        prev=RebalanceEvent(t,e,x,w,status);events.append(prev)
        audit.append(dict(Signal_Date=close.index[t],Execution_Date=close.index[e],Exit_Date=close.index[x],Action=status,Signal_action=signal_action,Holding_sessions=x-e,Expected_utility_gain=gain,Signal_predicted_turnover=planned_turnover,Forecast_mean=raw.mean(),Optimizer_mean=mu.mean(),Max_Stock=w.max(),Max_Sector=(A@w).max(),Effective_holdings=1/(w@w)))
    daily,rb,weights=simulate_schedule(close,events,cost_bps)
    # Gross replay of exactly the same weights, not re-optimized at zero cost.
    gross,_,_=simulate_schedule(close,events,0.)
    reb=pd.DataFrame(rb).merge(pd.DataFrame(audit),on=['Signal_Date','Execution_Date','Exit_Date'],validate='one_to_one')
    if (reb.Action=='NO_TRADE').any():
        assert np.max(np.abs(reb.loc[reb.Action=='NO_TRADE','Turnover']))<1e-7
    stats=performance(daily.to_numpy(),cost_bps)
    stats.update(Gross_return=float((1+gross).prod()-1),Gross_turnover_mean=float(reb.Turnover.iloc[1:].mean()),No_trade=int((reb.Action=='NO_TRADE').sum()),Risk_repairs=int((reb.Action=='RISK_ONLY_REPAIR').sum()),Fallbacks=int((reb.Action=='FALLBACK').sum()),Mean_effective=float(reb.Effective_holdings.mean()),Max_stock=float(reb.Max_Stock.max()),Max_sector=float(reb.Max_Sector.max()))
    return stats,daily,reb,pd.DataFrame(weights)


def schedules(close,base):
    a,b,dates=dates_for(close)
    val=[(t,t+1,t+6) for t in range(a,b-6,5) if t+6<b]
    orig=pd.read_csv(base/'m6_rebalance_portfolios.csv',parse_dates=['Signal_Date','Execution_Date','Exit_Date']).query("Strategy=='Equal weight'")
    test=[tuple(close.index.get_loc(getattr(r,c)) for c in ['Signal_Date','Execution_Date','Exit_Date']) for r in orig.itertuples()]
    assert len(test)==58 and test[0][0]==b
    return val,test


def coarsen(schedule,periods=4):
    return [(chunk[0][0],chunk[0][1],chunk[-1][2]) for i in range(0,len(schedule),periods) if (chunk:=schedule[i:i+periods])]


def fixed_equal(close,schedule):
    w=np.full(close.shape[1],1/close.shape[1]); events=[RebalanceEvent(t,e,x,w,'Equal weight') for t,e,x in schedule]
    d,rb,_=simulate_schedule(close,events,10.);g,_,_=simulate_schedule(close,events,0.);stats=performance(d.to_numpy(),10.)
    stats.update(Gross_return=float((1+g).prod()-1),Gross_turnover_mean=float(pd.DataFrame(rb).Turnover.iloc[1:].mean()),No_trade=0,Risk_repairs=0,Fallbacks=0,Mean_effective=float(len(w)),Max_stock=float(w.max()))
    return stats,d


def run(root=ROOT,output=ROOT/'outputs'):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    f,close,base,extra,reg,cutoff=make_features(root/'data/nova_market_data.csv')
    a,b,dates=dates_for(close);sec=f.drop_duplicates('Ticker').set_index('Ticker').Sector.reindex(close.columns).to_numpy()
    tab,pred,logs,ics,panels,omega,chosen,best,gate=forecasts(f,close,base,extra)
    tab.to_csv(output/'forecast_horizons.csv',index=False);pred.to_csv(output/'forecast_predictions.csv',index=False);logs.to_csv(output/'forecast_refit_audit.csv',index=False)
    ics.to_csv(output/'daily_rank_ic.csv',index=False);ics.groupby(['Model','Partition','Regime']).IC.agg(['mean','count']).reset_index().to_csv(output/'regime_diagnostics.csv',index=False)
    print('FORECASTS\n',tab[['Model','Partition','MAE_ratio','Rank_IC','Top3_minus_bottom3']].to_string(index=False),flush=True)
    print('Chosen by gate',chosen,'best rank',best,'gate',gate,flush=True)
    vs,ts=schedules(close,root/'baseline');
    # Evaluate horizon forecasts specifically at the 5-session trade signals; this is a diagnostic, not a selection rule.
    signal_rows=[]
    for part,sch in [('validation',vs),('test',ts)]:
        q=f[f.Date.isin([close.index[t] for t,_,_ in sch])][['Date','Ticker','y5']].rename(columns={'y5':'Target_5D'}).copy()
        for m in tab.Model.unique():
            u=panels[m,part].stack().rename('Forecast').reset_index()
            z=q.merge(u,on=['Date','Ticker'],validate='one_to_one');assert len(z)==len(q)
            signal_rows.append(dict(Partition=part,Model=m,Signals=z.Date.nunique(),**assess(z,z.Forecast)))
    pd.DataFrame(signal_rows).to_csv(output/'rebalance_signal_diagnostics.csv',index=False)
    risk,glog,vmetrics=risk_panels(close,[t for t,_,_ in vs+ts]);glog.to_csv(output/'garch_refit_audit.csv',index=False)
    vmetrics['Partition']=np.where(vmetrics.Signal_Date<dates[b],'validation','test');vmetrics.to_csv(output/'variance_predictions.csv',index=False)
    vr=vmetrics.groupby(['Partition','Method']).agg(QLIKE=('QLIKE','mean'),MAE=('Absolute_Error','mean'),Rows=('QLIKE','size'),Mean_shrinkage=('Shrinkage','mean')).reset_index();vr.to_csv(output/'risk_forecast_comparison.csv',index=False)
    print('RISK\n',vr.to_string(index=False),flush=True)
    # Tune only on validation with fixed 5D adaptive Ridge and sample covariance.
    reference='5D relative Ridge';vrows=[]
    for gam in (1.,2.,4.):
        for hur in (0.,.0002,.0005):
            st,_,_,_=backtest(close,vs,panels[reference,'validation'],risk,sec,gamma=gam,hurdle=hur)
            vrows.append(dict(Gamma=gam,Hurdle_bps=hur*10000,**st))
    grid=pd.DataFrame(vrows);grid.to_csv(output/'validation_policy_grid.csv',index=False)
    # Prefer higher validation Sharpe, ties lower turnover, then lower hurdle.
    row=grid.sort_values(['sharpe_rf0','Gross_turnover_mean','Hurdle_bps'],ascending=[False,True,True]).iloc[0];gam=float(row.Gamma);hur=float(row.Hurdle_bps/10000)
    # Prespecified staged ablation. GARCH and BL are challengers, not selected by test results.
    settings=[('Adaptive Ridge + Sharpe (recomputed)',reference,'sample',0.,0.,False,'sharpe'),
              ('Adaptive Ridge + MV (no cost objective)',reference,'sample',0.,0.,False,'mv'),
              ('Turnover-aware MV (1x actual cost)',reference,'sample',1.,0.,False,'mv'),
              ('Validation-selected turnover + no-trade',reference,'sample',gam,hur,False,'mv'),
              ('Turnover + covariance shrinkage',reference,'shrinkage',gam,hur,False,'mv'),
              ('Turnover + GARCH risk',reference,'GARCH+shrinkage',gam,hur,False,'mv'),
              ('Turnover + Black-Litterman',reference,'shrinkage',gam,hur,True,'mv'),
              ('Turnover + horizon/regime challenger',best,'shrinkage',gam,hur,False,'mv'),
              ('Horizon/regime + MV (no cost objective)',best,'shrinkage',0.,0.,False,'mv'),
              ('20D relative Ridge + turnover/shrinkage','20D relative Ridge','shrinkage',gam,hur,False,'mv')]
    # Paired no-ML control: same shrinkage covariance, penalties, constraints, and schedule, historical means.
    for part,sch in [('validation',vs),('test',ts)]:
        hist=pd.DataFrame([close.pct_change(fill_method=None).iloc[t-59:t+1].mean().to_numpy()*5 for t,_,_ in sch],index=[close.index[t] for t,_,_ in sch],columns=close.columns)
        panels['Historical 60D mean',part]=hist
    settings.append(('Historical mean + same turnover/shrinkage','Historical 60D mean','shrinkage',gam,hur,False,'mv'))
    settings.append(('Min-variance + same turnover/shrinkage','Zero','shrinkage',gam,hur,False,'mv'))
    for part,sch in [('validation',vs),('test',ts)]:panels['Zero',part]=pd.DataFrame(0.,index=[close.index[t] for t,_,_ in sch],columns=close.columns)
    summaries=[];daily_all={};weights=[];rebalances=[]
    for part,sch in [('validation',vs),('test',ts)]:
        for name,m,k,g,h,bl,mode in settings:
            # BL view-error calibration consumes validation; its test is causal, its validation would not be.
            if bl and part=='validation':continue
            st,d,rb,w=backtest(close,sch,panels[m,part],risk,sec,k,g,h,omega[m] if bl else None,mode)
            summaries.append(dict(Partition=part,Strategy=name,Forecast=m,Risk=k,Gamma=g,Hurdle_bps=h*10000,Black_Litterman=bl,**st))
            if part=='test':daily_all[name]=d
            rebalances.append(rb.assign(Partition=part,Strategy=name));weights.append(w.assign(Partition=part,Strategy=name))
        # Retrospective holding-frequency sensitivity, not a new selected policy. Coarsen 5D intervals to 20D, final partial period.
        for name,m in [('20D regime + 20-session holding','20D regime Ridge'),('20D relative + 20-session holding','20D relative Ridge'),('Historical mean + 20-session holding','Historical 60D mean')]:
            st,d,rb,w=backtest(close,coarsen(sch),panels[m,part],risk,sec,'shrinkage',gam,hur,None,'mv')
            summaries.append(dict(Partition=part,Strategy=name,Forecast=m,Risk='shrinkage',Gamma=gam,Hurdle_bps=hur*10000,Black_Litterman=False,**st))
            if part=='test':daily_all[name]=d
            rebalances.append(rb.assign(Partition=part,Strategy=name));weights.append(w.assign(Partition=part,Strategy=name))
        st,d=fixed_equal(close,sch)
        summaries.append(dict(Partition=part,Strategy='Equal weight (matched)',Forecast='No ML',Risk='No optimization',**st))
        if part=='test':daily_all['Equal weight (matched)']=d
        print(part,'portfolios done',flush=True)
    baseline=pd.read_csv(root/'baseline/daily_returns.csv',index_col='Date',parse_dates=True)
    existing=pd.read_csv(root/'baseline/portfolio_comparison.csv').set_index('Strategy')
    for name in ['Equal weight','Markowitz (historical)','ML-optimized','Enhanced forecast + diversified Sharpe','Sector neutral (no ML)','Rank-aware constrained Sharpe','Rank-aware 25% tilt']:
        s=baseline[name];assert s.index.equals(next(iter(daily_all.values())).index)
        daily_all[name]=s
        st=performance(s.to_numpy(),10.)
        # Preserve comparable original equal-weight and latest rank-aware gross-turnover via old schedule/weight exports.
        summaries.append(dict(Partition='test',Strategy=name,Forecast='Existing baseline',Risk='Existing baseline',**st))
    comp=pd.DataFrame(summaries);comp.to_csv(output/'portfolio_comparison.csv',index=False);pd.DataFrame(daily_all).to_csv(output/'daily_returns.csv',index_label='Date');pd.concat(rebalances).to_csv(output/'rebalance_audit.csv',index=False);pd.concat(weights).to_csv(output/'weights.csv',index=False)
    # Paired circular 20-day block bootstrap, research uncertainty, no multiple-test adjustment.
    d=pd.DataFrame(daily_all);rng=np.random.default_rng(2026);n=len(d);idx=np.stack([np.concatenate([(i+np.arange(20))%n for i in rng.integers(0,n,int(np.ceil(n/20)))])[:n] for _ in range(2000)])
    ref=d['Equal weight'].to_numpy();ci=[]
    for col in d:
        delta=d[col].to_numpy()-ref
        lo,hi=np.quantile(delta[idx].mean(axis=1)*252,[.025,.975]);ci.append(dict(Strategy=col,Annualized_mean_difference=delta.mean()*252,CI_low=lo,CI_high=hi))
    pd.DataFrame(ci).to_csv(output/'paired_bootstrap.csv',index=False)
    meta=dict(training_boundary=str(dates[a].date()),test_boundary=str(dates[b].date()),validation_rebalances=len(vs),test_rebalances=len(ts),stock_cap=STOCK,sector_cap=SECTOR,min_effective=8,actual_cost_bps=10,risk_aversion=RISK,turnover_multiplier=gam,no_trade_hurdle_bps=hur*10000,selection='Maximum validation Sharpe among 3x3 penalty/hurdle grid; no tuning on test',validation_best_forecast=best,forecast_gate_passed=gate,forecast_gate_selected=chosen,forecast_gate='Validation IC > .03, positive top-bottom spread and MAE no worse than horizon-specific training mean; otherwise retain 5D relative Ridge for research',regime_volatility_cutoff=cutoff,regime_definition='20-session equal-weight daily-close proxy volatility exceeds initial training 75th percentile: Volatile; else nonnegative 20-session compounded proxy: Uptrend; otherwise Downtrend',GARCH='Gaussian QMLE zero mean, 504 daily returns, refit >=21 sessions apart, update variance through signal close, t+2..t+6 variance sum, shrinkage correlation',BL='Identity views, delta=2.5, tau=.05, sector-neutral proxy prior, validation MSE per stock scaled to 5-day units as diagonal Omega, posterior mean only',model_features=base,regime_extra_features=extra,holding_frequency_sensitivity='Added after initial test comparison; 20-session groups of four original periods, final shorter period; five-day inputs rescaled linearly to the actual holding length, same daily dates and fees; no selection on these diagnostic results',BL_validation_omitted=True,additional_ablation='20D matched no-cost objective, 20D non-regime model and trade-signal diagnostics added after the initial test comparison; all exploratory, no revised model selected',previous_holdout_seen=True,research_only=True,data_quality=market_quality(pd.read_csv(root/'data/nova_market_data.csv')))
    (output/'design.json').write_text(json.dumps(meta,indent=2))
    print('VALIDATION GRID\n',grid[['Gamma','Hurdle_bps','sharpe_rf0','total_return','Gross_turnover_mean','No_trade']].to_string(index=False),flush=True)
    print('TEST\n',comp.query("Partition=='test'")[['Strategy','total_return','Gross_return','sharpe_rf0','Gross_turnover_mean','No_trade','Risk_repairs','Fallbacks']].to_string(index=False),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=ROOT/'outputs');args=p.parse_args();run(ROOT,args.output)
