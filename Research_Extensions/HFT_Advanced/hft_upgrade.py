"""NovaFin Module 7 research extension: snapshot-label proxies, not executable P&L."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.linear_model import LogisticRegression,Ridge,LinearRegression
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
from sklearn.metrics import f1_score,accuracy_score,balanced_accuracy_score,log_loss,mean_absolute_error,mean_squared_error,classification_report
from sklearn.dummy import DummyClassifier
from xgboost import XGBClassifier,XGBRegressor
import joblib
ROOT=Path(__file__).resolve().parent
CLASSES=['DOWN','FLAT','UP']; CAT=['Stock','Event_Type','Trade_Side']; SEED=42
SCENARIOS={'base':(1.,1.,0.),'moderate':(1.25,1.5,.5),'adverse':(1.5,2.,1.),'severe':(2.,3.,2.)}

def prepare(d):
    d=d.copy(); d['Source_Row_ID']=np.arange(len(d)); d['Day']=pd.to_datetime(d.Trading_Day,format='%d-%m-%Y'); d['EventDT']=pd.to_datetime(d.Timestamp,format='%d-%m-%Y %H:%M')
    if not d.Day.equals(d.EventDT.dt.normalize()) or set(d.Price_Move_Class)!=set(CLASSES): raise ValueError('Invalid dates/labels')
    return d.sort_values(['Day','EventDT','Source_Row_ID'],kind='stable').reset_index(drop=True)

def features(d):
    # Contemporaneous snapshot features only. Never infer within-minute event order.
    b=d[[f'Bid_Size_{k}' for k in (1,2,3)]].to_numpy(float); a=d[[f'Ask_Size_{k}' for k in (1,2,3)]].to_numpy(float)
    bp=d[[f'Bid_Price_{k}' for k in (1,2,3)]].to_numpy(float); ap=d[[f'Ask_Price_{k}' for k in (1,2,3)]].to_numpy(float)
    book=np.column_stack([b,a,bp,ap]); assert np.isfinite(book).all() and (book>0).all() and (ap[:,0]>=bp[:,0]).all()
    assert not (np.diff(bp,axis=1)>0).any() and not (np.diff(ap,axis=1)<0).any()
    mid=(bp[:,0]+ap[:,0])/2; spread=(ap[:,0]-bp[:,0])/mid*1e4; total=(b+a).sum(1); f=d[CAT].copy()
    for k in range(3):
        f[f'OBI_L{k+1}']=(b[:,k]-a[:,k])/(b[:,k]+a[:,k]); f[f'Log_Depth_L{k+1}']=np.log1p(b[:,k]+a[:,k]); f[f'Level_Spread_L{k+1}_bps']=(ap[:,k]-bp[:,k])/mid*1e4
    f['OBI_3Level']=(b.sum(1)-a.sum(1))/total; f['Log_Total_Depth']=np.log1p(total)
    f['Microprice_Deviation_bps']=((ap[:,0]*b[:,0]+bp[:,0]*a[:,0])/(a[:,0]+b[:,0])-mid)/mid*1e4; f['Last_Deviation_bps']=(d.Last_Price-mid)/mid*1e4
    f['Volatility_bps']=d.Short_Term_Volatility*1e4; f['Arrival_Rate']=d.Order_Arrival_Rate; f['Cancellation_Rate']=d.Cancellation_Rate
    f['Cancellation_to_Arrival']=d.Cancellation_Rate/(1+d.Order_Arrival_Rate); f['Log_Trade_Volume']=np.log1p(d.Trade_Volume); f['Trade_to_Depth']=d.Trade_Volume/total; f['Top_Depth_Share']=(b[:,0]+a[:,0])/total
    w=np.array([1.,.5,1/3]); f['Depth_Weighted_Imbalance']=np.sum((b-a)*w,axis=1)/np.sum((b+a)*w,axis=1)
    f['Imbalance_times_Volatility']=f.OBI_L1*f.Volatility_bps; f['Spread_to_Volatility']=spread/np.maximum(f.Volatility_bps,1e-8)
    assert np.isfinite(f.drop(columns=CAT)).all().all() and not f[CAT].isna().any().any()
    return f

def split_days(d):
    days=np.sort(d.Day.unique()); assert len(days)==20
    return {k:np.flatnonzero(d.Day.isin(v)) for k,v in zip(['train','calibration','validation','test'],[days[:10],days[10:12],days[12:16],days[16:]])}

def net_proxy(signal,actual_bps,spread_bps,scenario='base'):
    mult,fee,slip=SCENARIOS[scenario]; s=np.asarray(signal); return np.where(s!=0,s*np.asarray(actual_bps)-mult*np.asarray(spread_bps)-fee-slip,0.)

def policy_signal(pred,spread,vol,edge,confidence=None,conf_min=0.,spread_cap=np.inf,vol_cap=np.inf):
    pred=np.asarray(pred); spread=np.asarray(spread); vol=np.asarray(vol); ok=(np.abs(pred)-spread-1.>=edge)&(spread<=spread_cap)&(vol<=vol_cap)&(pred!=0)
    if confidence is not None: ok &= np.asarray(confidence)>=conf_min
    return np.where(ok,np.sign(pred),0).astype(int)

def summarize(signal,ret,spread,days,scenario='base'):
    signal=np.asarray(signal); active=signal!=0; net=net_proxy(signal,ret,spread,scenario); means=pd.DataFrame({'day':days,'net':net}).groupby('day').net.mean(); n=len(means); mu=float(means.mean()); rad=float(t.ppf(.975,n-1)*means.std(ddof=1)/np.sqrt(n)) if n>1 else np.nan
    return {'events':len(signal),'signals':int(active.sum()),'coverage':float(active.mean()),'mean_net_bps_per_signal':float(net[active].mean()) if active.any() else np.nan,'mean_net_bps_per_event_equal_day':mu,'positive_days':int((means>0).sum()),'days':n,'day_t_interval_low_bps':mu-rad,'day_t_interval_high_bps':mu+rad,'positive_signal_fraction':float((net[active]>0).mean()) if active.any() else np.nan,'direction_hit_rate':float((signal[active]*np.asarray(ret)[active]>0).mean()) if active.any() else np.nan}

def metrics(y,p):
    pred=np.argmax(p,axis=1); return {'accuracy':accuracy_score(y,pred),'macro_f1':f1_score(y,pred,labels=[0,1,2],average='macro',zero_division=0),'balanced_accuracy':balanced_accuracy_score(y,pred),'log_loss':log_loss(y,p,labels=[0,1,2]),'multiclass_brier':np.mean(np.sum((p-np.eye(3)[y])**2,axis=1)),'flat_recall':float(np.mean(pred[y==1]==1))}

def allocate(baseline):
    a=baseline.copy(); a['Original_INR_crore']=a.INR_crore; a.loc[a.Capital_bucket.eq('Liquidity reserve'),'INR_crore']=260
    ix=a.Capital_bucket.eq('HFT live trading'); a.loc[ix,'Capital_bucket']='HFT research and conditional trading'; a.loc[ix,'INR_crore']=10; a.loc[ix,'Release_Status']='Staged; zero live today'; a.loc[ix,'Rationale']='1 crore data/validation, 2 crore conditional pilot, 7 crore scale reserve; approval and verified event/fill data required'
    a.loc[a.Capital_bucket.eq('Liquidity reserve'),'Rationale']='Proposed 10 crore transfer to HFT envelope, conditional on Treasury confirming liquidity floor and cash-flow units'
    a.loc[a.Capital_bucket.eq('Equity investments'),'Release_Status']='Paper trade; conditional pilot under review'; a.loc[a.Capital_bucket.eq('Equity investments'),'Rationale']='21.19% retrospective net return versus 17.50% equal weight, lower Sharpe (1.67 vs 1.84); verified prices and prospective results needed'
    a['Change_INR_crore']=a.INR_crore-a.Original_INR_crore; a['Automatic_live_risk_release_INR_crore']=0
    assert a.INR_crore.sum()==1000 and a.Change_INR_crore.sum()==0; return a

def main(out=ROOT/'outputs',data=ROOT/'data'):
    out=Path(out); data=Path(data); out.mkdir(parents=True,exist_ok=True); d=prepare(pd.read_csv(data/'nova_hft_orderbook.zip')); f=features(d); split=split_days(d); tr,ca,va,te=[split[k] for k in ('train','calibration','validation','test')]
    y=pd.Categorical(d.Price_Move_Class,categories=CLASSES).codes; ret=d.Future_Return_100ms.to_numpy()*1e4; spread=f.Level_Spread_L1_bps.to_numpy(); vol=f.Volatility_bps.to_numpy(); days=d.Day.dt.strftime('%Y-%m-%d').to_numpy(); assert np.isfinite(ret).all() and (y>=0).all()
    prep=ColumnTransformer([('num',StandardScaler(),[c for c in f if c not in CAT]),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),CAT)],sparse_threshold=0); X=prep.fit_transform(f.iloc[tr]); XX=prep.transform(f)
    xkw=dict(n_estimators=85,max_depth=3,learning_rate=.08,subsample=.9,colsample_bytree=.9,n_jobs=4,random_state=SEED)
    classifiers={'Prior':DummyClassifier(strategy='prior'),'Logistic':LogisticRegression(max_iter=500,random_state=SEED),'WeightedLogistic':LogisticRegression(max_iter=500,class_weight='balanced',random_state=SEED),'HistGradientBoost':HistGradientBoostingClassifier(max_iter=70,max_leaf_nodes=15,learning_rate=.08,early_stopping=False,random_state=SEED),'XGBoost':XGBClassifier(**xkw,objective='multi:softprob',eval_metric='mlogloss'),'WeightedXGBoost':XGBClassifier(**xkw,objective='multi:softprob',eval_metric='mlogloss')}
    rows=[]; per=[]; pred_scores={}; artifacts={'preprocessor':prep,'features':list(f.columns),'classifiers':{},'regressors':{}}; class_means=np.array([ret[tr][y[tr]==k].mean() for k in range(3)])
    for name,model in classifiers.items():
        print('classifier',name,flush=True); kw={}
        if name=='WeightedXGBoost': kw['sample_weight']=len(tr)/(3*np.bincount(y[tr])[y[tr]])
        model.fit(X,y[tr],**kw); raw=model.predict_proba(XX); cal=LogisticRegression(max_iter=500,random_state=SEED).fit(np.log(np.clip(raw[ca],1e-8,1)),y[ca]); calibrated=cal.predict_proba(np.log(np.clip(raw,1e-8,1))); artifacts['classifiers'][name]=(model,cal)
        for variant,p in [('raw',raw),('calibrated',calibrated)]:
            label=f'{name}_{variant}'
            for part in ['validation','test']:
                idx=split[part]; rows.append({'model':label,'split':part,**metrics(y[idx],p[idx])}); cr=classification_report(y[idx],np.argmax(p[idx],axis=1),labels=[0,1,2],target_names=CLASSES,output_dict=True,zero_division=0)
                for cl in CLASSES: per.append({'model':label,'split':part,'class':cl,**cr[cl]})
            if name!='Prior': pred_scores[label]={'prediction':p@class_means,'probs':p}
    cls=pd.DataFrame(rows); champion=cls.query("split=='validation'").sort_values(['macro_f1','log_loss'],ascending=[False,True]).iloc[0].model; cls.to_csv(out/'classification_comparison.csv',index=False); pd.DataFrame(per).to_csv(out/'per_class_metrics.csv',index=False)
    regressors={'Ridge':Ridge(alpha=10.),'HistGradientBoostReg':HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=15,learning_rate=.07,early_stopping=False,random_state=SEED),'XGBoostReg':XGBRegressor(**xkw)}; rr=[]
    for name,model in regressors.items():
        print('regressor',name,flush=True); model.fit(X,ret[tr]); raw=model.predict(XX); cal=LinearRegression().fit(raw[ca,None],ret[ca]); pred=cal.predict(raw[:,None]); artifacts['regressors'][name]=(model,cal); pred_scores[name]={'prediction':pred,'probs':None}
    for name,pred in [('Zero',np.zeros(len(d))),('TrainMean',np.full(len(d),ret[tr].mean()))]+[(n,s['prediction']) for n,s in pred_scores.items()]:
        for part in ['validation','test']:
            idx=split[part]; rr.append({'model':name,'split':part,'MAE_bps':mean_absolute_error(ret[idx],pred[idx]),'RMSE_bps':mean_squared_error(ret[idx],pred[idx])**.5,'correlation':np.corrcoef(ret[idx],pred[idx])[0,1] if np.std(pred[idx])>1e-10 else np.nan,'direction_accuracy':np.mean(np.sign(ret[idx])==np.sign(pred[idx]))})
    pd.DataFrame(rr).to_csv(out/'return_forecast_comparison.csv',index=False)
    # Frozen grid: maximize equal-day mean moderate-stress proxy per observed event on validation only.
    caps={'none':(np.inf,np.inf),'q95':(np.quantile(spread[tr],.95),np.quantile(vol[tr],.95)),'q90':(np.quantile(spread[tr],.90),np.quantile(vol[tr],.90))}; trials=[]; best_score=0.; best=None; _,groups=np.unique(days[va],return_inverse=True); counts=np.bincount(groups)
    for name,s in pred_scores.items():
        pred=s['prediction']; probs=s['probs']; conf=None if probs is None else np.where(pred>=0,probs[:,2],probs[:,0])
        for edge in [0.,.25,.5,1.,2.]:
            for cap,(sc,vc) in caps.items():
                for cm in ([0.,.55,.65,.75] if probs is not None else [0.]):
                    key=f'{name}|edge={edge}|{cap}|conf={cm}'; sig=policy_signal(pred[va],spread[va],vol[va],edge,None if conf is None else conf[va],cm,sc,vc)
                    base=np.bincount(groups,weights=net_proxy(sig,ret[va],spread[va],'base'))/counts; mod=np.bincount(groups,weights=net_proxy(sig,ret[va],spread[va],'moderate'))/counts
                    n=int(np.count_nonzero(sig)); pos=int((mod>0).sum()); score=float(mod.mean()); eligible=n>=100 and pos>=3 and base.mean()>0
                    trials.append({'policy':key,'model':name,'edge_bps':edge,'cap':cap,'confidence_min':cm,'spread_cap_bps':sc,'vol_cap_bps':vc,'signals':n,'validation_base_bps_per_event':base.mean(),'validation_moderate_bps_per_event':score,'moderate_positive_days':pos,'eligible':eligible})
                    if eligible and score>best_score: best_score=score; best={'policy':key,'model':name,'edge_bps':edge,'cap':cap,'confidence_min':cm,'spread_cap_bps':sc,'vol_cap_bps':vc}
    trials.append({'policy':'NO_TRADE','model':'none','signals':0,'validation_base_bps_per_event':0.,'validation_moderate_bps_per_event':0.,'moderate_positive_days':0,'eligible':True}); pd.DataFrame(trials).sort_values('validation_moderate_bps_per_event',ascending=False).to_csv(out/'validation_policy_grid.csv',index=False)
    if best is None: best={'policy':'NO_TRADE','model':'none','edge_bps':0.,'cap':'none','confidence_min':0.,'spread_cap_bps':None,'vol_cap_bps':None}
    print('selected',best,flush=True)
    legacy=pd.read_csv(data/'m9_hft_test_signals.csv').set_index('Source_Row_ID'); leg=legacy.loc[d.Source_Row_ID.iloc[te]].Signal.to_numpy(int); assert np.allclose(legacy.loc[d.Source_Row_ID.iloc[te]].Future_Return_100ms.to_numpy()*1e4,ret[te])
    if best['model']=='none': enhanced=np.zeros(len(te),int); pred=np.zeros(len(d))
    else:
        s=pred_scores[best['model']]; pred=s['prediction']; p=s['probs']; conf=None if p is None else np.where(pred>=0,p[:,2],p[:,0]); enhanced=policy_signal(pred[te],spread[te],vol[te],best['edge_bps'],None if conf is None else conf[te],best['confidence_min'],best['spread_cap_bps'],best['vol_cap_bps'])
    policies={'Legacy_logistic_0.60':leg,'Enhanced_selected':enhanced,'No_trade':np.zeros(len(te),int)}; sums=[]; dayrows=[]; stockrows=[]; events=d.iloc[te][['Source_Row_ID','Day','Timestamp','Stock','Price_Move_Class']].copy(); events['Future_return_bps']=ret[te]; events['Spread_bps']=spread[te]; events['Volatility_bps']=vol[te]; events['Predicted_return_bps']=pred[te]; events['Executable_PnL']=False
    for name,sig in policies.items():
        events[name+'_signal']=sig
        for scen in SCENARIOS:
            net=net_proxy(sig,ret[te],spread[te],scen); sums.append({'policy':name,'scenario':scen,**summarize(sig,ret[te],spread[te],days[te],scen)}); events[name+'_'+scen+'_proxy_bps']=net
            for day in np.unique(days[te]):
                m=days[te]==day; dayrows.append({'policy':name,'scenario':scen,'day':day,**summarize(sig[m],ret[te][m],spread[te][m],days[te][m],scen)})
            for stock in d.Stock.unique():
                m=d.Stock.iloc[te].to_numpy()==stock; stockrows.append({'policy':name,'scenario':scen,'stock':stock,**summarize(sig[m],ret[te][m],spread[te][m],days[te][m],scen)})
    for name,frame in [('policy_stress_comparison',sums),('daily_diagnostics',dayrows),('stock_diagnostics',stockrows)]: pd.DataFrame(frame).to_csv(out/(name+'.csv'),index=False)
    events.to_csv(out/'test_event_predictions.csv',index=False)
    pd.DataFrame([{'stage':'Data engineering and paper replay','INR_crore':1,'live_risk_release_now_INR_crore':0,'gate':'Budget approval; verified event sequencing, timestamp resolution and fee/quote units'}, {'stage':'Controlled live pilot','INR_crore':2,'live_risk_release_now_INR_crore':0,'gate':'Independent prospective event/fill replay >=60 sessions; positive net matched-fill results under base and moderate stress; risk and compliance sign-off'}, {'stage':'Scaling reserve','INR_crore':7,'live_risk_release_now_INR_crore':0,'gate':'Successful pilot, reconciled fills, capacity/market impact, limits and rollback; separate board approval'}]).to_csv(out/'hft_staged_capital.csv',index=False)
    allocate(pd.read_csv(data/'m11_board_allocation.csv')).to_csv(out/'module9_provisional_allocation.csv',index=False)
    pd.DataFrame([{'split':k,'days':len(set(days[idx])),'rows':len(idx),'first_day':days[idx[0]],'last_day':days[idx[-1]]} for k,idx in split.items()]).to_csv(out/'split_audit.csv',index=False)
    best_json={k:(None if isinstance(v,(float,np.floating)) and not np.isfinite(v) else v) for k,v in best.items()}; summary={'rows':len(d),'trading_days':d.Day.nunique(),'stocks':d.Stock.nunique(),'repeated_stock_minute_rows':int(d.duplicated(['Stock','EventDT'],keep=False).sum()),'minute_precision_only':bool(d.Timestamp.str.fullmatch(r'\d{2}-\d{2}-\d{4} \d{2}:\d{2}').all()),'future_return_reconciliation_max_abs':float(np.max(np.abs(d.Future_Price_100ms/((d.Bid_Price_1+d.Ask_Price_1)/2)-1-d.Future_Return_100ms))),'features':list(f.columns),'n_numeric_features':len(f.columns)-len(CAT),'selected_classifier_by_validation_macro_f1':champion,'selected_policy':best_json,'validation_moderate_bps_per_event':best_score,'class_means_train_bps':dict(zip(CLASSES,class_means.tolist())),'cost_scenarios':{k:{'spread_multiplier':v[0],'round_trip_fee_bps':v[1],'slippage_bps':v[2]} for k,v in SCENARIOS.items()},'signal_policy_note':'Unexecuted research proxy; no executable fills, sequencing, nonoverlap or portfolio P&L. Same test days examined earlier.','hft_envelope_INR_crore':10,'live_risk_release_now_INR_crore':0}
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)); artifacts['class_means_train_bps']=class_means; artifacts['policy']=best_json; artifacts['classifier_champion']=champion; joblib.dump(artifacts,out/'hft_research_models.joblib',compress=3); print(pd.DataFrame(sums).to_string(index=False),flush=True); print('classifier champion',champion,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--output',type=Path,default=ROOT/'outputs'); ap.add_argument('--data',type=Path,default=ROOT/'data'); args=ap.parse_args(); main(args.output,args.data)
