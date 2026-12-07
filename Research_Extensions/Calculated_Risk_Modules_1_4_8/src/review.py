"""Retrospective research extension for NovaFin submission modules 1,2,3,4,8.
Freeze the candidate menus and policy assumptions; selection uses validation only.
Existing holdouts are reused, never represented as independent validation.
"""
from pathlib import Path
import argparse, json, warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.dummy import DummyClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, mean_absolute_error, mean_squared_error
from xgboost import XGBClassifier
from ml_utils import stratified_split, whole_date_split, scenario_npv, ecl_values, optimal_cost_threshold
from risk_modules import black_scholes_greeks, option_bounds
from run_analysis import preprocessor

ROOT=Path(__file__).resolve().parents[1]; SEED=42

def binary(y,p):
    return {'auc':roc_auc_score(y,p),'ap':average_precision_score(y,p),'brier':brier_score_loss(y,p),'n':len(y),'positives':int(np.sum(y))}
def pipeline(x,est,scale=True): return Pipeline([('prep',preprocessor(x,scale)),('est',est)])
def fit_scores(x,y,tr,va,te,models):
    preds={}; rows=[]
    for name, model in models.items():
        model.fit(x.iloc[tr],y.iloc[tr]); preds[name]={}
        for split,idx in [('validation',va),('test',te)]:
            p=model.predict_proba(x.iloc[idx])[:,1];preds[name][split]=p
            rows.append({'model':name,'split':split,**binary(y.iloc[idx],p)})
    return pd.DataFrame(rows),preds

def selected_on(df,metric,ascending):
    return df[df.split=='validation'].sort_values([metric,'model'],ascending=[ascending,True]).model.iloc[0]

def npv_scenario(d,years=3,total_cost=False,revenue_mult=1.,cost_mult=1.,rate_shift=0.):
    inv=d.Initial_Investment.to_numpy(); annual=d.Operating_Cost.to_numpy()*cost_mult/(3 if total_cost else 1)
    rev=d[['Revenue_Year1','Revenue_Year2','Revenue_Year3']].to_numpy()*revenue_mult
    if years>3: rev=np.column_stack([rev]+[rev[:,-1]]*(years-3))
    r=np.maximum(d.Discount_Rate.to_numpy()+rate_shift,.01);p=d.Predicted_Success.to_numpy()
    success=((rev-annual[:,None])/(1+r[:,None])**np.arange(1,years+1)).sum(1)-inv
    failure=-inv+.35*inv/(1+r)**years
    expected=p*success+(1-p)*failure
    denom=success-failure
    be=np.divide(-failure,denom,out=np.full(len(inv),np.inf),where=denom>0)
    return success,failure,expected,be

def module1(root,out):
    d=pd.read_csv(root/'data/strategic_initiatives.csv'); old=pd.read_csv(root/'baseline/m1_initiative_decisions.csv')
    x=d.drop(columns=['Historical_Success','Initiative_ID','Revenue_Year1','Revenue_Year2','Revenue_Year3','Expected_ROI']).copy(); y=d.Historical_Success
    tr,va,te=stratified_split(y,SEED)
    x['cost_to_investment']=d.Operating_Cost/d.Initial_Investment
    x['growth_minus_interest']=d.Business_Growth-d.Interest_Rate
    models={'TrainPrior':DummyClassifier(strategy='prior'),'EngineeredLogistic':pipeline(x,LogisticRegression(C=.1,max_iter=1500,random_state=SEED)),
            'ShallowForest':pipeline(x,RandomForestClassifier(n_estimators=160,max_depth=3,min_samples_leaf=10,random_state=SEED,n_jobs=2),False),
            'ShallowBoost':pipeline(x,HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=5,min_samples_leaf=15,l2_regularization=5,random_state=SEED),False)}
    a,p=fit_scores(x,y,tr,va,te,models); chosen=selected_on(a,'auc',False);a['selected_on_validation']=a.model.eq(chosen);a.to_csv(out/'m1_model_comparison.csv',index=False)
    # Finance sensitivity retains original cross-fitted prior probabilities. No challenger is used in funding.
    d=old.sort_values('Initiative_ID').reset_index(drop=True);sens=[]; detail=d[['Initiative_ID','Business_Unit','Risk_Rating','Predicted_Success','Decision']].copy()
    for name,kwargs in [('Original base',{}),('Original upside',dict(revenue_mult=1.1,cost_mult=.8,rate_shift=-.02)),('Operating cost total over 3 years',dict(total_cost=True)),('5 years flat year-3 revenue',dict(years=5)),('5 years and adverse revenues/costs',dict(years=5,revenue_mult=.9,cost_mult=1.2,rate_shift=.02))]:
        s,f,e,be=npv_scenario(d,**kwargs); detail[name+'_expected_npv']=e;detail[name+'_break_even_success_prob']=np.where(np.isfinite(be),be,np.nan)
        sens.append({'scenario':name,'positive_expected_npv':int((e>0).sum()),'positive_success_npv_at_p1':int((s>0).sum()),'positive_expected_npv_low_medium_risk':int(((e>0)&d.Risk_Rating.isin(['Low','Medium'])).sum()),'median_expected_npv_source_units':float(np.median(e))})
    detail['diligence_priority']=np.where((detail['Original upside_expected_npv']>0)&detail.Risk_Rating.isin(['Low','Medium']),'Priority diligence; no full funding',np.where(detail['Original upside_expected_npv']>0,'High risk diligence','Rework economics before reconsideration'))
    detail.to_csv(out/'m1_initiative_scenarios.csv',index=False); pd.DataFrame(sens).to_csv(out/'m1_scenario_comparison.csv',index=False)
    return {'selected':chosen,'validation_auc':float(a.query('model==@chosen and split=="validation"').auc.iloc[0]),'test_auc':float(a.query('model==@chosen and split=="test"').auc.iloc[0]),'priority_diligence':int(detail.diligence_priority.str.startswith('Priority').sum()),'original_reviews':int((d.Decision=='Review').sum()),'scenarios':sens}

def module2(root,out):
    d=pd.read_csv(root/'data/nova_loans.csv'); y=d.Default_Flag; tr,va,te=stratified_split(y,SEED)
    x=d.drop(columns=['Customer_ID','Default_Flag','Interest_Rate']).copy(); old=joblib.load(root/'baseline/m2_pd_model.joblib')
    xe=x.copy(); xe['loan_income']=d.Loan_Amount/d.Annual_Income.clip(lower=1);xe['existing_income']=d.Existing_Loan/d.Annual_Income.clip(lower=1);xe['collateral_coverage']=d.Collateral_Value/d.Loan_Amount;xe['total_debt_income_proxy']=(d.Existing_Loan+d.Loan_Amount)/d.Annual_Income.clip(lower=1)
    cv=StratifiedKFold(3,shuffle=True,random_state=SEED)
    models={'EngineeredCalibratedLogistic':CalibratedClassifierCV(pipeline(xe,LogisticRegression(C=.3,max_iter=1500,random_state=SEED)),method='sigmoid',cv=cv,n_jobs=1),
            'EngineeredCalibratedBoost':CalibratedClassifierCV(pipeline(xe,HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=9,min_samples_leaf=30,l2_regularization=5,random_state=SEED),False),method='sigmoid',cv=cv,n_jobs=1)}
    a,p=fit_scores(xe,y,tr,va,te,models); oldrows=[];p['ExistingCalibratedLogistic']={}
    for split,idx in [('validation',va),('test',te)]:
        pr=old.predict_proba(x.iloc[idx])[:,1];p['ExistingCalibratedLogistic'][split]=pr;oldrows.append({'model':'ExistingCalibratedLogistic','split':split,**binary(y.iloc[idx],pr)})
    a=pd.concat([pd.DataFrame(oldrows),a],ignore_index=True); chosen=selected_on(a,'brier',True);a['selected_on_validation']=a.model.eq(chosen);a.to_csv(out/'m2_model_comparison.csv',index=False)
    rows=[];details=[]
    for split,idx in [('validation',va),('test',te)]:
        ds=d.iloc[idx].reset_index(drop=True); orig=p['ExistingCalibratedLogistic'][split];new=p[chosen][split]; E=ds.Loan_Amount.to_numpy();C=ds.Collateral_Value.to_numpy(); actual=ds.Default_Flag.to_numpy();cov=C/E
        lgd,loss=ecl_values(orig,E,C,.7);base=(orig<.12)&(loss/E<.07)&(cov>=.4)
        # New risk tier: no expansion into original Reject decisions; use stress recovery 50% and cap PD.
        origreject=(orig>=.3)|(loss/E>=.18);lgd_stress,loss_stress=ecl_values(new,E,C,.5)
        stress_lgd_orig,stress_loss_orig=ecl_values(orig,E,C,.5)
        # Fixed policy alternatives; no test tuning. Retain existing approval pool for comparison, not loan authority.
        for policy,mask,score in [('Existing approve rule',base,orig),('Stress-screened existing',base&(orig*stress_lgd_orig<=.07),orig),('Controlled PD <=15% expansion',base|(~base&~origreject&(new<=.15)&(loss_stress/E<=.07)&(cov>=.4)),new),('Controlled PD <=20% expansion',base|(~base&~origreject&(new<=.20)&(loss_stress/E<=.07)&(cov>=.4)),new)]:
            lgd70,loss70=ecl_values(score,E,C,.7);lgd50,loss50=ecl_values(score,E,C,.5)
            selected_ead=E[mask].sum(); frac=lambda v: float(v/selected_ead) if selected_ead else np.nan
            # 5% illustrative financing+ops hurdle only: annual-equivalent margin assumes PD and rate refer to same one-period exposure; NOT an estimated profit.
            rate=ds.Interest_Rate.to_numpy()/100;margin=rate-.05-loss50/E
            for group in ['All','Corporate','Retail']:
                maskg=mask if group=='All' else mask&ds.Customer_Type.eq(group).to_numpy();den=E[maskg].sum()
                f=lambda v: float(v/den) if den else np.nan
                rows.append({'split':split,'policy':policy,'segment':group,'selected_count':int(maskg.sum()),'incremental_vs_original':int((maskg&~base).sum()),'ead_source_units':float(den),'ead_share':float(den/E[ds.Customer_Type.eq(group).to_numpy() if group!='All' else np.ones(len(ds),bool)].sum()),'predicted_ecl_rate_recovery70':f(loss70[maskg].sum()),'predicted_ecl_rate_recovery50':f(loss50[maskg].sum()),'observed_default_rate':float(actual[maskg].mean()) if maskg.any() else np.nan,'observed_loss_proxy_rate_recovery50':f((actual[maskg]*lgd50[maskg]*E[maskg]).sum()),'positive_margin_scenario_share':float((margin[maskg]>0).mean()) if maskg.any() else np.nan})
            for i in np.flatnonzero(mask):details.append({'split':split,'policy':policy,'Customer_ID':int(ds.Customer_ID[i]),'pd':score[i],'stress_ecl_rate':loss50[i]/E[i],'illustrative_margin_rate':margin[i],'is_incremental':bool(not base[i])})
    pd.DataFrame(rows).to_csv(out/'m2_policy_comparison.csv',index=False);pd.DataFrame(details).to_csv(out/'m2_policy_selected_rows.csv',index=False)
    return {'selected':chosen,'test_auc':float(a.query('model==@chosen and split=="test"').auc.iloc[0]),'test_brier':float(a.query('model==@chosen and split=="test"').brier.iloc[0])}

def fraud_counts(y,p,threshold,prevention=1.,alert_cost=500.,tp_cost=False):
    y=np.asarray(y,bool);a=np.asarray(p)>=threshold;tp=int((a&y).sum());fp=int((a&~y).sum());fn=int((~a&y).sum())
    cost=10000*(int(y.sum())-prevention*tp)+alert_cost*(int(a.sum()) if tp_cost else fp)
    return dict(alerts=int(a.sum()),alert_rate=float(a.mean()),tp=tp,fp=fp,fn=fn,precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),cost=cost,saving=10000*int(y.sum())-cost)

def choose_fraud_policy(y,p,prevention=.75,alert_cost=500.,cap=.10):
    order=np.argsort(-p,kind='stable'); scores=p[order]; labels=np.asarray(y)[order];n=len(p)
    ends=np.r_[np.flatnonzero(scores[:-1]!=scores[1:]),n-1];k=np.r_[0,ends+1];tp=np.r_[0,np.cumsum(labels)[ends]]
    th=np.r_[np.nextafter(float(scores[0]),np.inf),scores[ends]];cost=10000*(labels.sum()-prevention*tp)+alert_cost*k
    valid=np.flatnonzero(k<=cap*n+1e-12);i=valid[np.lexsort((k[valid],cost[valid]))[0]]
    return float(th[i])

def module3(root,out):
    d=pd.read_csv(root/'data/nova_transactions.csv');d['time']=pd.to_datetime(d.Timestamp,format='mixed');d=d.sort_values('time').reset_index(drop=True); y=d.Fraud_Flag
    d['amount_vs_history']=d.Amount/d.Historical_Avg_Transaction;d['hour']=d.time.dt.hour;d['weekday']=d.time.dt.dayofweek
    x=d.drop(columns=['Transaction_ID','Customer_ID','Timestamp','time','Fraud_Flag','Device_ID']); xe=x.copy();xe['log_amount_ratio']=np.log1p(x.amount_vs_history);xe['hour_sin']=np.sin(2*np.pi*x.hour/24);xe['hour_cos']=np.cos(2*np.pi*x.hour/24);xe['weekend']=(x.weekday>=5).astype(int)
    tr,va,te=whole_date_split(d.time);dates=np.sort(d.time.iloc[tr].dt.normalize().unique());cut=int(.75*len(dates));fit=tr[d.time.iloc[tr].dt.normalize().isin(dates[:cut]).to_numpy()];cal=tr[d.time.iloc[tr].dt.normalize().isin(dates[cut:]).to_numpy()]
    baseline=joblib.load(root/'baseline/m3_fraud_model.joblib');models={'ExistingRF':(baseline['model'],x)}
    for name,est in [('Boost',HistGradientBoostingClassifier(max_iter=140,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=4,random_state=SEED)),('XGBoost',XGBClassifier(n_estimators=180,max_depth=3,learning_rate=.06,subsample=.85,colsample_bytree=.9,reg_lambda=5,random_state=SEED,n_jobs=2,eval_metric='logloss'))]:
        base=pipeline(xe,est,False).fit(xe.iloc[fit],y.iloc[fit]); model=CalibratedClassifierCV(FrozenEstimator(base),method='sigmoid').fit(xe.iloc[cal],y.iloc[cal]);models[name]=(model,xe)
    rows=[];pred={}; pol=[];thresholds={}
    for name,(m,z) in models.items():
        pv=m.predict_proba(z.iloc[va])[:,1];pt=m.predict_proba(z.iloc[te])[:,1];pred[name]=(pv,pt)
        for split,idx,ps in [('validation',va,pv),('test',te,pt)]:rows.append({'model':name,'split':split,**binary(y.iloc[idx],ps)})
        th=choose_fraud_policy(y.iloc[va],pv); thresholds[name]=th
        for split,idx,ps in [('validation',va,pv),('test',te,pt)]:
            for scenario,prevention,ac,allalert in [('Brief assumptions',1,500,False),('Planning stress',.75,500,True),('Adverse stress',.5,750,True)]:
                pol.append({'model':name,'policy':'Cost-aware threshold','split':split,'scenario':scenario,'threshold':th,**fraud_counts(y.iloc[idx],ps,th,prevention,ac,allalert)})
    oldth=baseline['threshold'];pv,pt=pred['ExistingRF']
    for split,idx,ps in [('validation',va,pv),('test',te,pt)]:
        for scenario,prevention,ac,allalert in [('Brief assumptions',1,500,False),('Planning stress',.75,500,True),('Adverse stress',.5,750,True)]:pol.append({'model':'ExistingRF','policy':'Original threshold','split':split,'scenario':scenario,'threshold':oldth,**fraud_counts(y.iloc[idx],ps,oldth,prevention,ac,allalert)})
    pol=pd.DataFrame(pol); elig=pol.query('split=="validation" and scenario=="Planning stress" and policy=="Cost-aware threshold"'); selected=elig.sort_values(['cost','alerts','model']).model.iloc[0]
    a=pd.DataFrame(rows);a['selected_on_validation']=a.model.eq(selected);a.to_csv(out/'m3_model_comparison.csv',index=False);pol['selected_new_policy']=pol.model.eq(selected)&pol.policy.eq('Cost-aware threshold');pol.to_csv(out/'m3_policy_stress.csv',index=False)
    ptest=pred[selected][1];q=d.iloc[te][['Transaction_ID','Timestamp','Fraud_Flag']].copy();q['score']=ptest;q['investigate']=ptest>=thresholds[selected];q.to_csv(out/'m3_new_holdout_queue.csv',index=False)
    return {'selected':selected,'threshold':thresholds[selected],'test_base':pol.query('selected_new_policy and split=="test" and scenario=="Brief assumptions"').iloc[0].to_dict(),'test_stress':pol.query('selected_new_policy and split=="test" and scenario=="Planning stress"').iloc[0].to_dict()}

def module4(root,out):
    d=pd.read_csv(root/'data/nova_customers.csv'); y=d.Churn_Flag;tr,va,te=stratified_split(y,SEED);x=d.drop(columns=['Customer_ID','Churn_Flag','Estimated_CLV']).copy()
    xe=x.copy();xe['complaints_per_year']=d.Complaints/(d.Relationship_Length_Years+1);xe['activity_per_product']=d.Transactions_Per_Month/d.Products_Held.clip(lower=1);xe['balance_income_ratio']=d.Account_Balance/d.Annual_Income.clip(lower=1);xe['investment_income_ratio']=d.Investment_Balance/d.Annual_Income.clip(lower=1);xe['loan_income_ratio']=d.Loan_Balance/d.Annual_Income.clip(lower=1)
    cv=StratifiedKFold(3,shuffle=True,random_state=SEED)
    models={'TrainPrior':DummyClassifier(strategy='prior'),'EngineeredBalancedLogistic':CalibratedClassifierCV(pipeline(xe,LogisticRegression(C=.1,class_weight='balanced',max_iter=1500,random_state=SEED)),cv=cv,method='sigmoid',n_jobs=1), 'EngineeredBoost':CalibratedClassifierCV(pipeline(xe,HistGradientBoostingClassifier(max_iter=60,max_leaf_nodes=7,min_samples_leaf=40,l2_regularization=5,random_state=SEED),False),cv=cv,method='sigmoid',n_jobs=1)}
    a,p=fit_scores(xe,y,tr,va,te,models);old=joblib.load(root/'baseline/m4_churn_model.joblib');p['ExistingChurn']={};rr=[]
    for split,idx in [('validation',va),('test',te)]:pr=old.predict_proba(x.iloc[idx])[:,1];p['ExistingChurn'][split]=pr;rr.append({'model':'ExistingChurn','split':split,**binary(y.iloc[idx],pr)})
    a=pd.concat([pd.DataFrame(rr),a],ignore_index=True);chosen=selected_on(a,'ap',False);c=a.query('model==@chosen and split=="validation"').iloc[0];prior=a.query('model=="TrainPrior" and split=="validation"').ap.iloc[0];gate=bool(chosen!='TrainPrior' and c.auc>=.6 and c.ap>=1.2*prior);a['selected_on_validation']=a.model.eq(chosen);a.to_csv(out/'m4_churn_model_comparison.csv',index=False)
    clv=pd.read_csv(root/'baseline/m4_customer_retention_rank.csv').set_index('Customer_ID').loc[d.Customer_ID,'Predicted_CLV'].to_numpy(); rows=[]
    for split,idx in [('validation',va),('test',te)]:
        actual=y.iloc[idx].to_numpy();n=int(.2*len(idx));val=clv[idx];ids=d.Customer_ID.iloc[idx].to_numpy();pp=p[chosen][split];obsclv=d.Estimated_CLV.iloc[idx].to_numpy()
        for name,score in [('CLV only',val),('Churn only',pp),('Churn times CLV',pp*val)]:
            ix=np.lexsort((ids,-score))[:n];rows.append({'split':split,'ranking':name,'n':n,'observed_churns':int(actual[ix].sum()),'churn_capture':float(actual[ix].sum()/actual.sum()),'synthetic_clv_of_observed_churners':float((actual[ix]*obsclv[ix]).sum()),'mean_predicted_clv':float(val[ix].mean())})
        rows.append({'split':split,'ranking':'Random expectation','n':n,'observed_churns':float(actual.sum()*n/len(idx)),'churn_capture':n/len(idx),'synthetic_clv_of_observed_churners':float((actual*obsclv).sum()*n/len(idx)),'mean_predicted_clv':float(val.mean())})
    pd.DataFrame(rows).to_csv(out/'m4_targeting_comparison.csv',index=False)
    # Contact economics in same unspecified source units; illustrative incremental absolute churn reduction.
    top=np.argsort(-clv,kind='stable')[:1000]; avg=float(clv[top].mean());economics=[]
    for cost_fraction in [.0025,.005,.01,.02]:
        cost=cost_fraction*avg
        for retained_fraction in [.25,.5,1.]:economics.append({'contact_cost_fraction_of_mean_estimated_clv':cost_fraction,'retained_value_fraction':retained_fraction,'mean_estimated_clv_source_units':avg,'contact_cost_source_units':cost,'break_even_absolute_churn_reduction':cost_fraction/retained_fraction})
    pd.DataFrame(economics).to_csv(out/'m4_campaign_break_even.csv',index=False)
    return {'selected':chosen,'gate':gate,'test_auc':float(a.query('model==@chosen and split=="test"').auc.iloc[0]),'test_ap':float(a.query('model==@chosen and split=="test"').ap.iloc[0])}

def option_price(d,vol=None,spot=None,maturity=None):
    return black_scholes_greeks(d.Spot if spot is None else spot,d.Strike,d.Time_to_Maturity if maturity is None else maturity,d.Interest_Rate,d.Volatility if vol is None else vol,d.Option_Type.eq('Call'))['price']
def implied_vol(d,market,lo,hi):
    # 0..5 absolute volatility, strict quote bounds, explicit unavailable status.
    valid=(market>lo+1e-8)&(market<hi-1e-8)&(d.Time_to_Maturity.to_numpy()>0)&(market<=option_price(d,np.full(len(d),5.)))
    a=np.zeros(len(d));b=np.full(len(d),5.)
    for _ in range(48):
        mid=(a+b)/2;price=option_price(d,mid);a=np.where(price<market,mid,a);b=np.where(price>=market,mid,b)
    return np.where(valid,(a+b)/2,np.nan)
def module8(root,out):
    d=pd.read_csv(root/'data/nova_options.csv'); base=pd.read_csv(root/'baseline/m10_option_prices_greeks.csv').set_index('Option_ID').loc[d.Option_ID].reset_index();y=d.Market_Price.to_numpy(); bs=option_price(d);lo,hi=option_bounds(d.Spot,d.Strike,d.Time_to_Maturity,d.Interest_Rate,d.Option_Type.eq('Call'));tr=np.flatnonzero(base.Split=='train');va=np.flatnonzero(base.Split=='validation');te=np.flatnonzero(base.Split=='test')
    x=d[['Underlying','Option_Type','Spot','Strike','Time_to_Maturity','Volatility','Interest_Rate']].copy();x['log_moneyness']=np.log(d.Spot/d.Strike);x['forward_log_moneyness']=x.log_moneyness+d.Interest_Rate*d.Time_to_Maturity;x['sqrt_maturity']=np.sqrt(d.Time_to_Maturity);x['vol_sqrt_t']=d.Volatility*x.sqrt_maturity;x['bs_spot_ratio']=bs/d.Spot;x['intrinsic_spot_ratio']=lo/d.Spot
    scale=np.maximum(bs,.01*d.Spot.to_numpy());iv=implied_vol(d,y,lo,hi); valid=np.isfinite(iv)&(iv>0); iv_train=tr[valid[tr]]
    preds={'Black-Scholes':bs,'Existing Ridge residual':base.Ridge_Residual_Price.to_numpy(),'Existing RF residual':base.RF_Residual_Price.to_numpy()};res=(y-bs)/scale
    for name,est in [('Relative residual Ridge',Ridge(alpha=100)),('Relative residual robust boosting',HistGradientBoostingRegressor(loss='absolute_error',max_iter=100,max_leaf_nodes=9,min_samples_leaf=50,l2_regularization=5,random_state=SEED))]:
        model=pipeline(x,est,not 'boosting' in name).fit(x.iloc[tr],res[tr]);preds[name]=np.clip(bs+scale*model.predict(x),lo,hi)
    ivtarget=np.log(np.maximum(iv,.001)/d.Volatility.to_numpy());model=pipeline(x,Ridge(alpha=150)).fit(x.iloc[iv_train],ivtarget[iv_train]);forecastvol=np.clip(d.Volatility.to_numpy()*np.exp(np.clip(model.predict(x),-2,2)),.001,5.);preds['Implied-volatility adjustment']=np.clip(option_price(d,forecastvol),lo,hi)
    rows=[]; outside=(y<lo-.01)|(y>hi+.01)
    for name,p in preds.items():
        for split,idx in [('validation',va),('test',te)]:
            rows.append({'model':name,'split':split,'mae':mean_absolute_error(y[idx],p[idx]),'rmse':np.sqrt(mean_squared_error(y[idx],p[idx])),'relative_scaled_mae':float(np.mean(np.abs(y[idx]-p[idx])/scale[idx])),'n':len(idx)})
    a=pd.DataFrame(rows);chosen=selected_on(a,'mae',True);a['selected_on_validation']=a.model.eq(chosen);a.to_csv(out/'m8_pricing_model_comparison.csv',index=False)
    b=d[['Option_ID','Underlying','Option_Type','Spot','Strike','Volatility','Time_to_Maturity']].copy();b['split']=base.Split;b['market']=y;b['bs']=bs;b['market_outside_bounds']=outside;b['implied_vol']=iv;b['selected_model']=chosen;b['selected_price']=preds[chosen];b.to_csv(out/'m8_option_review.csv',index=False)
    segments=[];money=np.where(d.Option_Type.eq('Call'),d.Spot/d.Strike,d.Strike/d.Spot);cat=np.where(money<.95,'OTM',np.where(money>1.05,'ITM','Near money'))
    for label in ['OTM','Near money','ITM']:
        idx=te[cat[te]==label];segments.append({'segment':label,'n':len(idx),'bs_mae':mean_absolute_error(y[idx],bs[idx]),'selected_mae':mean_absolute_error(y[idx],preds[chosen][idx]),'outside_bounds_count':int(outside[idx].sum())})
    pd.DataFrame(segments).to_csv(out/'m8_moneyness_diagnostics.csv',index=False)
    # Same near-money option as original example; 100 long contracts with multiplier 1.
    ex=d.loc[d.Option_ID.eq(7001075)].copy();s=float(ex.Spot.iloc[0]);vol=float(ex.Volatility.iloc[0]);t=float(ex.Time_to_Maturity.iloc[0]);q=100
    g=black_scholes_greeks(ex.Spot,ex.Strike,ex.Time_to_Maturity,ex.Interest_Rate,ex.Volatility,ex.Option_Type.eq('Call'));delta=float(g['delta'][0]);px=float(g['price'][0]); gamma=float(g['gamma'][0]);vega=float(g['vega'][0]);hedge=-q*delta; stress=[]
    for shock,dv,days in [(-.1,0,0),(.1,0,0),(-.05,.05,0),(.05,-.05,0),(0,.05,0),(0,-.05,0),(0,0,30),(-.1,.10,30),(.1,.10,30)]:
        news=s*(1+shock);newv=max(.001,vol+dv);newt=max(0,t-days/365);newp=float(option_price(ex,np.array([newv]),np.array([news]),np.array([newt]))[0]);unhedged=q*(newp-px);hedged=unhedged+hedge*(news-s);stress.append({'spot_shock':shock,'volatility_abs_shock':dv,'elapsed_days':days,'option_qty_long':q,'underlying_hedge_qty':hedge,'option_base_price':px,'option_stress_price':newp,'unhedged_pnl_source_units':unhedged,'delta_hedged_pnl_source_units':hedged,'delta_gamma_vega_approx_without_theta':q*(delta*(news-s)+.5*gamma*(news-s)**2+vega*dv)})
    pd.DataFrame(stress).to_csv(out/'m8_hedge_stress.csv',index=False)
    return {'selected':chosen,'test_mae':float(a.query('model==@chosen and split=="test"').mae.iloc[0]),'outside_bounds':int(outside.sum()),'iv_available':int(valid.sum()),'sample_option':7001075,'delta_hedge_qty':hedge,'stress':stress}

def capital(root,out):
    d=pd.read_csv(root/'baseline/module9_provisional_allocation.csv');caps={'Corporate lending':(20.,'Conditional risk-based lending pilot; individual underwriting and verified PD horizon, stress LGD and affordability'), 'Retail lending':(15.,'Conditional affordability and collateral-screened pilot; monitor vintage losses'), 'Digital banking / fraud':(5.,'Conditional investigation pilot and fraud operations; cost/mitigation and staffing verification; no automatic block'), 'Wealth / retention':(.1,'Conditional randomized contact experiment, spend capped by verified offer costs and break-even uplift'), 'Equity investments':(10.,'Conditional diversified equity pilot after prospective net risk-adjusted comparison and data verification'), 'Liquidity reserve':(0.,'Treasury liquidity floor must be verified before transfer to HFT'), 'Derivatives hedging':(5.,'Conditional hedge premium/margin buffer only against verified positions, contract terms and stress loss; not speculative notional'), 'HFT research and conditional trading':(3.,'1 data/validation + 2 conditional live pilot; 7 reserve; 60 prospective sessions and executable cost/fill evidence')}
    d['Conditional_initial_stage_cap_INR_crore']=d.Capital_bucket.map(lambda k:caps[k][0]);d['Remaining_reserved_INR_crore']=d.INR_crore-d.Conditional_initial_stage_cap_INR_crore;d['Stage_release_conditions']=d.Capital_bucket.map(lambda k:caps[k][1]);d['Automatic_live_risk_release_INR_crore']=0.;d.to_csv(out/'proposed_staged_allocation.csv',index=False)
    return {'budget':float(d.INR_crore.sum()),'conditional_initial_caps':float(d.Conditional_initial_stage_cap_INR_crore.sum()),'remaining_reserved':float(d.Remaining_reserved_INR_crore.sum()),'automatic_release':0.}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=ROOT);parser.add_argument('--out',type=Path);args=parser.parse_args();root=args.root.resolve();out=args.out or root/'outputs';out.mkdir(parents=True,exist_ok=True)
    s={}
    for key,f in [('module1',module1),('module2',module2),('module3',module3),('module4',module4),('module8',module8),('capital',capital)]:
        print('Running',key,flush=True);s[key]=f(root,out); print(key,json.dumps(s[key],default=str)[:1000],flush=True)
    (out/'summary.json').write_text(json.dumps(s,indent=2,default=lambda v: v.item() if hasattr(v,'item') else str(v)))
if __name__=='__main__':main()
