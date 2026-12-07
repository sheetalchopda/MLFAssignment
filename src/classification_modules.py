"""Reviewed corporate, lending, fraud and customer analyses.

Every model is selected using validation data. The reused test slice is an
evaluation of the corrected procedure, not a new blind or prospective trial.
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, IsolationForest
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_predict
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score, average_precision_score
from sklearn.base import clone
from ml_utils import (validate_columns, validate_binary, stratified_split, whole_date_split,
    binary_metrics, bootstrap_auc, calibration_table, optimal_cost_threshold,
    operational_cost, honest_cohort_scores, scenario_npv, ecl_values, linear_logodds_shap)


def _models(c,X,calibrated=False):
    logistic=Pipeline([('prep',c.preprocessor(X)),('clf',LogisticRegression(max_iter=1500,random_state=c.SEED))])
    forest=Pipeline([('prep',c.preprocessor(X,False)),('clf',RandomForestClassifier(
        n_estimators=120,min_samples_leaf=8,max_features='sqrt',random_state=c.SEED,n_jobs=2))])
    models={'TrainPrior':DummyClassifier(strategy='prior'),'Logistic':logistic,'RandomForest':forest}
    if calibrated:
        cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=c.SEED)
        models['CalibratedLogistic']=CalibratedClassifierCV(clone(logistic),method='sigmoid',cv=cv,n_jobs=1)
    return models


def _fit_candidates(c,X,y,tr,va,selection='roc_auc',calibrated=False):
    models=_models(c,X,calibrated);metrics={}
    for name,model in models.items():
        model.fit(X.iloc[tr],y.iloc[tr])
        metrics[name]=binary_metrics(y.iloc[va],model.predict_proba(X.iloc[va])[:,1])
    if selection=='brier':
        selected=min(metrics,key=lambda n:metrics[n]['brier'])
    else:
        selected=max(metrics,key=lambda n:(metrics[n][selection],-metrics[n]['brier']))
    return models[selected],selected,metrics,models


def _split_record(d,y,tr,va,te,time=None):
    result={}
    for name,ix in [('train',tr),('validation',va),('test',te)]:
        result[name]={'n':len(ix),'positives':int(y.iloc[ix].sum())}
        if time:
            result[name].update(start=str(d[time].iloc[ix].min()),end=str(d[time].iloc[ix].max()))
    return result


def _save_eval(c,prefix,d,ids,y,p,te):
    frame=d.iloc[te][ids].copy()
    frame['Observed_Target']=np.asarray(y.iloc[te])
    frame['Predicted_Probability']=p
    frame['Score_Provenance']='test_evaluation'
    frame.to_csv(c.OUT/f'{prefix}_test_predictions.csv',index=False)
    pd.DataFrame(calibration_table(y.iloc[te],p)).to_csv(c.OUT/f'{prefix}_calibration.csv',index=False)


def _explain_selected(c,prefix,model,X,tr,te,seed=42):
    """SHAP of the actual selected model, with an explicit output scale."""
    sample=X.iloc[te[:60]]
    if isinstance(model,Pipeline) and hasattr(model.named_steps['clf'],'coef_'):
        phi,base,names,error=linear_logodds_shap(model,X.iloc[tr],sample)
        method='Exact interventional linear SHAP for selected logistic log-odds'
        output_scale='log-odds'
    elif isinstance(model,DummyClassifier):
        phi=np.zeros((len(sample),X.shape[1]));names=list(X.columns)
        base=float(model.class_prior_[1]);error=0.
        method='Constant selected prior model; all feature SHAP values zero'
        output_scale='probability'
    else:
        # Monte Carlo permutations estimate interventional Shapley values on raw
        # feature groups. All backgrounds are training rows; no outcome is used.
        rg=np.random.default_rng(seed);names=list(X.columns);phi=np.zeros((len(sample),len(names)))
        n_perm=32;base=0.
        for _ in range(n_perm):
            ix=int(rg.choice(tr));row=X.iloc[ix]
            changed=pd.DataFrame([row.to_dict() for __ in range(len(sample))],columns=names)
            previous=model.predict_proba(changed)[:,1];base+=float(previous[0])/n_perm
            for j in rg.permutation(len(names)):
                changed[names[j]]=sample[names[j]].to_numpy()
                now=model.predict_proba(changed)[:,1]
                phi[:,j]+=(now-previous)/n_perm;previous=now
        error=float(np.max(np.abs(base+phi.sum(axis=1)-model.predict_proba(sample)[:,1])))
        if error>1e-8: raise AssertionError('Permutation SHAP additivity failed')
        method='Approximate interventional permutation SHAP of actual selected probability model; 32 permutations and training backgrounds'
        output_scale='probability'
    mean=np.mean(np.abs(phi),axis=0)
    summary=pd.DataFrame({'feature':names,'mean_abs_shap':mean}).sort_values('mean_abs_shap',ascending=False)
    summary.to_csv(c.OUT/f'{prefix}_shap_importance.csv',index=False)
    local=pd.DataFrame(phi,columns=names);local.insert(0,'source_row',np.asarray(te)[:len(sample)])
    local['expected_value']=base;local['reconstructed_output']=base+phi.sum(axis=1)
    local.to_csv(c.OUT/f'{prefix}_shap_local.csv',index=False)
    top=summary.head(10)
    fig,ax=plt.subplots(figsize=(8,4.5));ax.barh(top.feature.iloc[::-1],top.mean_abs_shap.iloc[::-1],color='#187c8c')
    ax.set_title('Selected model SHAP associations');ax.set_xlabel(f'Mean absolute attribution in {output_scale}')
    fig.tight_layout();fig.savefig(c.CHART/f'{prefix}_shap.png',dpi=150);plt.close(fig)
    return {'method':method,'output_scale':output_scale,'sample_size':len(sample),
            'additivity_max_error':error,'important_features':summary.head(7).to_dict('records'),
            'limitations':'Independent feature intervention assumption; correlated variables can share or distort attribution. No causal interpretation.'}


def module1(c):
    d=pd.read_csv(c.DATA/'strategic_initiatives.csv');c.audit(d,'strategic_initiatives')
    validate_columns(d,['Initiative_ID','Historical_Success','Initial_Investment','Revenue_Year1','Revenue_Year2','Revenue_Year3','Operating_Cost','Interest_Rate','Risk_Rating'],key='Initiative_ID')
    X=d.drop(columns=['Historical_Success','Initiative_ID','Revenue_Year1','Revenue_Year2','Revenue_Year3','Expected_ROI'])
    y=d.Historical_Success;tr,va,te=stratified_split(y,c.SEED)
    model,selected,val,_=_fit_candidates(c,X,y,tr,va)
    pt=model.predict_proba(X.iloc[te])[:,1]
    probabilities,provenance,fold=honest_cohort_scores(model,X,y,tr,va,te,c.SEED)
    d['Predicted_Success']=probabilities;d['Score_Provenance']=provenance;d['Training_OOF_Fold']=fold
    discount=np.maximum(d.Interest_Rate.to_numpy()/100+.04,.07)
    revenues=d[['Revenue_Year1','Revenue_Year2','Revenue_Year3']].to_numpy()
    I=d.Initial_Investment.to_numpy();cost=d.Operating_Cost.to_numpy()
    base,failure,expected=scenario_npv(I,revenues,cost,discount,probabilities)
    _,_,up=scenario_npv(I,revenues*1.10,cost*.80,np.maximum(discount-.02,.01),probabilities)
    _,_,down=scenario_npv(I,revenues*.90,cost*1.20,discount+.02,probabilities)
    d['Discount_Rate']=discount;d['Base_NPV']=base;d['Failure_NPV']=failure
    d['Expected_NPV']=expected;d['Adverse_Expected_NPV']=down;d['Optimistic_Expected_NPV']=up
    reliable=selected!='TrainPrior' and val[selected]['roc_auc']>=.60
    candidate=(expected>0)&(probabilities>=.65)&d.Risk_Rating.isin(['Low','Medium'])
    d['Rule_Candidate']=candidate
    d['Decision']=np.where(up<=0,'Reject','Review')
    if reliable: d.loc[candidate & (down>0),'Decision']='Fund'
    d['Decision_Reason']=np.where(d.Decision=='Reject','Even optimistic scenario has nonpositive expected NPV',
        'Human diligence required; model evidence or financial sensitivity insufficient for automatic funding')
    d.sort_values('Expected_NPV',ascending=False).to_csv(c.OUT/'m1_initiative_decisions.csv',index=False)
    by=d.groupby('Business_Unit',observed=True).Expected_NPV.mean()
    c.plot_bar(by.index,by.values,'Mean expected scenario NPV in source units','m1_npv_units.png',25)
    eda=d.groupby('Business_Unit').agg(n=('Initiative_ID','size'),investment=('Initial_Investment','mean'),roi=('Expected_ROI','mean'),historical_success=('Historical_Success','mean'))
    eda.to_csv(c.OUT/'m1_business_unit_eda.csv')
    _save_eval(c,'m1',d,['Initiative_ID'],y,pt,te)
    explain=_explain_selected(c,'m1',model,X,tr,te)
    joblib.dump(model,c.MODELS/'m1_success_model.joblib')
    c.results['modules']['1']={'title':'Corporate finance','rows':len(d),'success_rate':float(y.mean()),
        'selected_model':selected,'validation':val,'test':binary_metrics(y.iloc[te],pt),
        'test_auc_interval':bootstrap_auc(y.iloc[te],pt),'splits':_split_record(d,y,tr,va,te),
        'by_decision':d.Decision.value_counts().to_dict(),'positive_npv_count':int((expected>0).sum()),
        'mean_investment':float(d.Initial_Investment.mean()),'mean_roi_percent':float(d.Expected_ROI.mean()),
        'top_candidates':d.nlargest(5,'Expected_NPV')[['Initiative_ID','Business_Unit','Expected_NPV','Predicted_Success','Risk_Rating','Decision']].to_dict('records'),
        'model_funding_gate_passed':bool(reliable),'decision_status':'Manual financial diligence; no automatic funding authority',
        'sensitivity_counts':{'positive_adverse':int((down>0).sum()),'positive_base':int((expected>0).sum()),'positive_optimistic':int((up>0).sum())},
        'explainability':explain,
        'eda_correlations':{'growth_vs_roi':float(d.Business_Growth.corr(d.Expected_ROI)),'investment_vs_success':float(d.Initial_Investment.corr(y))},
        'assumptions':['Three annual revenues are scenario projections, not verified realized cash flows; excluded from classifier.',
        'Annual Operating_Cost is repeated in each of three years; no terminal growth value, tax, capex or working-capital adjustments.',
        'Discount rate max(7%, source interest rate plus four percentage points). Failure returns 35% salvage at end of year 3, discounted to time zero.',
        'Scenario upside uses revenue +10%, cost -20%, discount -2 points; downside reverses these. Scenarios are assumptions, not confidence bounds.',
        'Fund rule requires positive adverse expected NPV, acceptable risk and validation AUC at least 0.60. No real approval is authorized.',
        'Train-row decision probabilities are cross-fitted; validation rows influence model choice; test rows are marked separately.',
        'Source investment unit is unspecified and never converted into the Board crore budget.']}
    c.save()


def module2(c):
    d=pd.read_csv(c.DATA/'nova_loans.csv');c.audit(d,'nova_loans')
    validate_columns(d,['Customer_ID','Default_Flag','Customer_Type','Loan_Amount','Collateral_Value'],key='Customer_ID')
    # Offered rate may already encode an earlier decision; exclude it from primary underwriting.
    X=d.drop(columns=['Customer_ID','Default_Flag','Interest_Rate']);y=d.Default_Flag
    tr,va,te=stratified_split(y,c.SEED)
    model,selected,val,models=_fit_candidates(c,X,y,tr,va,selection='brier',calibrated=True)
    p=model.predict_proba(X.iloc[te])[:,1]
    pd_all,provenance,fold=honest_cohort_scores(model,X,y,tr,va,te,c.SEED)
    d['Predicted_PD']=pd_all;d['Score_Provenance']=provenance;d['Training_OOF_Fold']=fold
    d['LGD'],d['ECL']=ecl_values(pd_all,d.Loan_Amount,d.Collateral_Value)
    d['EAD']=d.Loan_Amount;d['ECL_pct_EAD']=d.ECL/d.EAD
    d['Risk_Category']=pd.cut(pd_all,[-1,.05,.15,.30,2],labels=['Low','Medium','High','Very High'],right=False).astype(str)
    cov=d.Collateral_Value/d.Loan_Amount
    d['Decision']=np.select([(pd_all<.12)&(d.ECL_pct_EAD<.07)&(cov>=.4),
        (pd_all>=.3)|(d.ECL_pct_EAD>=.18)],['Approve','Reject'],default='Review')
    d['Decision_Authority']='Illustrative review recommendation only'
    d['Observed_Default']=y
    cols=['Customer_ID','Customer_Type','Loan_Amount','Predicted_PD','Risk_Category','LGD','EAD','ECL','ECL_pct_EAD','Decision','Decision_Authority','Score_Provenance','Training_OOF_Fold','Observed_Default']
    d[cols].rename(columns={'Customer_ID':'Loan_ID_proxy_Customer_ID'}).to_csv(c.OUT/'m2_loan_decisions.csv',index=False)
    _save_eval(c,'m2',d,['Customer_ID'],y,p,te)
    sensitivity=[]
    for recovery in [.5,.7,.9]:
        _,loss=ecl_values(pd_all,d.Loan_Amount,d.Collateral_Value,recovery)
        sensitivity.append({'collateral_recovery':recovery,'ecl_source_units':float(loss.sum()),'ecl_over_ead':float(loss.sum()/d.Loan_Amount.sum())})
    pd.DataFrame(sensitivity).to_csv(c.OUT/'m2_ecl_sensitivity.csv',index=False)
    by=d.groupby('Customer_Type').Predicted_PD.mean();c.plot_bar(by.index,by.values,'Cross-fitted cohort mean PD','m2_pd.png')
    fullX=d.drop(columns=[k for k in d if k not in ['Customer_Type','Annual_Income','Employment_Length','Debt_to_Income','Credit_Score','Existing_Loan','Loan_Amount','Loan_Term_Months','Interest_Rate','Collateral_Value','Past_Default','Sector_Risk']])
    withrate=_models(c,fullX)['Logistic'].fit(fullX.iloc[tr],y.iloc[tr])
    no_rate=models['Logistic'].predict_proba(X.iloc[te])[:,1]
    with_rate_auc=float(roc_auc_score(y.iloc[te],withrate.predict_proba(fullX.iloc[te])[:,1]))
    explain=_explain_selected(c,'m2',model,X,tr,te)
    segments=[]
    for group,ix in d.iloc[te].groupby('Customer_Type').groups.items():
        ix=np.asarray(list(ix)); pp=model.predict_proba(X.loc[ix])[:,1]
        segments.append({'Customer_Type':group,**binary_metrics(y.loc[ix],pp)})
    joblib.dump(model,c.MODELS/'m2_pd_model.joblib')
    c.results['modules']['2']={'title':'Credit risk','rows':len(d),'default_rate':float(y.mean()),
        'selected_model':selected,'selection_metric':'Lowest validation Brier loss, with train-prior comparator',
        'validation':val,'test':binary_metrics(y.iloc[te],p),'test_auc_interval':bootstrap_auc(y.iloc[te],p),
        'splits':_split_record(d,y,tr,va,te),'average_pd':float(pd_all.mean()),
        'total_ead_source_units':float(d.EAD.sum()),'total_ecl_source_units':float(d.ECL.sum()),
        'weighted_ecl_rate':float(d.ECL.sum()/d.EAD.sum()),'test_ecl_rate':float(d.ECL.iloc[te].sum()/d.EAD.iloc[te].sum()),
        'decisions':d.Decision.value_counts().to_dict(),'test_decisions':d.Decision.iloc[te].value_counts().to_dict(),
        'types':d.groupby('Customer_Type').agg(loans=('Customer_ID','size'),PD=('Predicted_PD','mean'),ECL=('ECL','sum')).reset_index().to_dict('records'),
        'test_segment_metrics':segments,'no_rate_test_auc_logistic':float(roc_auc_score(y.iloc[te],no_rate)),
        'with_rate_test_auc_logistic':with_rate_auc,'rate_ablation_status':'Diagnostic only; primary feature exclusion is a timing decision, not selected by test AUC',
        'shap_status':explain['method'],'important_features':explain['important_features'],'explainability':explain,
        'calibration':calibration_table(y.iloc[te],p),'ecl_sensitivity':sensitivity,
        'decision_status':'Underwriting pilot with manual approval and independently defined default horizon',
        'assumptions':['Interest_Rate excluded from underwriting features because its decision timing is not known.',
        'Customer_ID is unique in supplied file, used as loan identifier proxy. Future multiple loans require a real Loan_ID and borrower-group split.',
        'Default horizon is unspecified; PD is the probability of the supplied label, not established 12-month or lifetime PD.',
        'EAD equals original Loan_Amount, not observed balance at default. LGD clips 1 - 70% collateral/EAD to [10%,90%].',
        'ECL is a simplified scenario loss without maturity discounting or regulatory staging; not IFRS 9 impairment.',
        'Train decisions use three-fold out-of-fold scores; separate test slice gives evaluation evidence. No automatic loan denial or approval.',
        'Customer-type diagnostics are not a protected-characteristic fairness audit; source lacks a full fairness evaluation design.']}
    c.save()


def module3(c):
    d=pd.read_csv(c.DATA/'nova_transactions.csv');c.audit(d,'nova_transactions')
    validate_columns(d,['Transaction_ID','Timestamp','Fraud_Flag','Amount','Historical_Avg_Transaction'],key='Transaction_ID')
    d['time']=pd.to_datetime(d.Timestamp,format='mixed');d=d.sort_values('time').reset_index(drop=True)
    if (d.Historical_Avg_Transaction<=0).any(): raise ValueError('Historical average transaction must be positive')
    d['amount_vs_history']=d.Amount/d.Historical_Avg_Transaction
    d['hour']=d.time.dt.hour;d['weekday']=d.time.dt.dayofweek
    X=d.drop(columns=['Transaction_ID','Customer_ID','Timestamp','time','Fraud_Flag','Device_ID']);y=d.Fraud_Flag
    validate_binary(y);tr,va,te=whole_date_split(d.time)
    training_dates=np.sort(d.time.iloc[tr].dt.normalize().unique());cut=int(.75*len(training_dates))
    fit=tr[d.time.iloc[tr].dt.normalize().isin(training_dates[:cut]).to_numpy()]
    cal=tr[d.time.iloc[tr].dt.normalize().isin(training_dates[cut:]).to_numpy()]
    candidates={};val={};thresholds={}
    for name,base in _models(c,X).items():
        if name=='TrainPrior':
            model=base.fit(X.iloc[fit],y.iloc[fit])
        else:
            base.fit(X.iloc[fit],y.iloc[fit])
            model=CalibratedClassifierCV(FrozenEstimator(base),method='sigmoid').fit(X.iloc[cal],y.iloc[cal])
        pv=model.predict_proba(X.iloc[va])[:,1]
        th,curve=optimal_cost_threshold(y.iloc[va],pv)
        val[name]={**binary_metrics(y.iloc[va],pv,th),'cost':operational_cost(y.iloc[va],pv,th)}
        candidates[name]=model;thresholds[name]=th
        curve.to_csv(c.OUT/f'm3_{name.lower()}_threshold_costs.csv',index=False)
    selected=min(val,key=lambda n:(val[n]['cost'],val[n]['alerts'],-val[n]['average_precision']))
    model=candidates[selected];threshold=thresholds[selected];pt=model.predict_proba(X.iloc[te])[:,1]
    metrics=binary_metrics(y.iloc[te],pt,threshold)
    cost=operational_cost(y.iloc[te],pt,threshold);none=float(y.iloc[te].sum()*10000)
    all_cost=float((len(te)-y.iloc[te].sum())*500)
    q=d.iloc[te][['Transaction_ID','Timestamp','Amount']].copy()
    q['Observed_Fraud']=y.iloc[te].to_numpy();q['Fraud_Score']=pt
    q['Decision']=np.where(pt>=threshold,'Investigate','Clear');q['Score_Provenance']='test_evaluation'
    q.to_csv(c.OUT/'m3_holdout_fraud_queue.csv',index=False)
    _save_eval(c,'m3',d,['Transaction_ID','Timestamp'],y,pt,te)
    fields=['Amount','Account_Age_Months','Historical_Avg_Transaction','Transaction_Frequency','amount_vs_history','hour','weekday']
    iso=Pipeline([('prep',c.preprocessor(X[fields])),('model',IsolationForest(n_estimators=120,contamination='auto',random_state=c.SEED,n_jobs=2))])
    iso.fit(X.iloc[fit][fields])
    av=-iso.decision_function(X.iloc[va][fields]);at=-iso.decision_function(X.iloc[te][fields])
    val_rate=val[selected]['alerts']/len(va)
    iso_cut=float(np.nextafter(av.max(),np.inf)) if val_rate==0 else float(np.quantile(av,1-val_rate))
    iso_flags=at>=iso_cut;iso_counts=binary_metrics(y.iloc[te],iso_flags.astype(float))['confusion']
    iso_cost=float(iso_counts['fn']*10000+iso_counts['fp']*500)
    pred=pt>=threshold;actual=y.iloc[te].to_numpy()
    individual=10000*((~pred)&(actual==1))+500*(pred&(actual==0))
    savings=10000*actual-individual
    daily=pd.DataFrame({'day':d.time.iloc[te].dt.normalize().to_numpy(),'savings':savings}).groupby('day').savings.sum().to_numpy()
    rg=np.random.default_rng(c.SEED);boot=np.array([rg.choice(daily,len(daily),True).sum() for _ in range(300)])
    cost_sensitivity=[]
    for fn_cost,fp_cost in [(5000,500),(10000,250),(10000,500),(10000,1000),(20000,500)]:
        pv=model.predict_proba(X.iloc[va])[:,1];th,_=optimal_cost_threshold(y.iloc[va],pv,fn_cost,fp_cost)
        cost_sensitivity.append({'miss_cost':fn_cost,'false_cost':fp_cost,'validation_threshold':th,
            'test_cost':operational_cost(y.iloc[te],pt,th,fn_cost,fp_cost),'test_never_flag_cost':float(actual.sum()*fn_cost)})
    pd.DataFrame(cost_sensitivity).to_csv(c.OUT/'m3_cost_sensitivity.csv',index=False)
    for field in ['Transaction_Type','Merchant_Category','Location']:
        d.groupby(field).agg(n=('Fraud_Flag','size'),frauds=('Fraud_Flag','sum'),fraud_rate=('Fraud_Flag','mean')).to_csv(c.OUT/f'm3_eda_{field.lower()}.csv')
    c.plot_bar(['Never flag','Flag all','Supervised','IsolationForest'],[none,all_cost,cost,iso_cost],
        'Test operational cost under brief assumptions in INR','m3_cost.png',10)
    joblib.dump({'model':model,'threshold':threshold,'features':list(X),'missed_fraud_cost':10000,'false_alarm_cost':500},c.MODELS/'m3_fraud_model.joblib')
    joblib.dump({'model':iso,'threshold':iso_cut,'features':fields},c.MODELS/'m3_isolation_forest.joblib')
    c.results['modules']['3']={'title':'Fraud','rows':len(d),'fraud_rate':float(y.mean()),'selected_model':selected,
        'selection_metric':'Minimum validation operational cost across model and exact threshold including never/all alert',
        'validation':val,'test_at_half':binary_metrics(y.iloc[te],pt),'threshold_selected_on_validation':threshold,
        'test_at_selected_threshold':metrics,'holdout_cost_inr':cost,'never_flag_cost_inr':none,'flag_all_cost_inr':all_cost,
        'holdout_alert_count':metrics['alerts'],'test_anomaly_pr_auc':float(average_precision_score(y.iloc[te],at)),
        'test_anomaly_roc_auc':float(roc_auc_score(y.iloc[te],at)),
        'anomaly_at_validation_matched_budget':{'validation_alert_rate_target':val_rate,'test_alerts':int(iso_flags.sum()),'test_cost':iso_cost,'confusion':iso_counts},
        'cost_savings_inr':none-cost,'cost_savings_fraction':(none-cost)/none if none else 0,
        'savings_day_bootstrap_interval':{'lower':float(np.quantile(boot,.025)),'upper':float(np.quantile(boot,.975)),'days':len(daily),'method':'300 resampled complete test days; conditional model, does not include selection uncertainty or fraud-label latency'},
        'splits':_split_record(d,y,tr,va,te,'time'),'base_fit_rows':len(fit),'calibration_rows':len(cal),
        'cost_sensitivity':cost_sensitivity,'decision_status':'Monitored investigation pilot; automatic blocking not justified',
        'assumptions':['Chronological complete-date train/validation/test splits. Training is divided into earlier model fit and later sigmoid calibration.',
        'Fraud labels are assumed mature at each cut; the file supplies no investigation/label delay. Historical average/frequency are assumed known at transaction time.',
        'False negative costs INR10000 and false positive INR500 from the brief; true-positive investigation costs and varying losses are omitted.',
        'Exact threshold search includes no alerts and all alerts. Ties prefer fewer alerts. Validation chooses both model and threshold.',
        'Isolation Forest fits no labels, then receives the same validation alert-rate budget; test alert counts can differ under drift.',
        'Repeated customers across time are allowed because prediction is future transactions for existing customers; this does not assess new-customer generalization.']}
    c.save()


def module4(c):
    d=pd.read_csv(c.DATA/'nova_customers.csv');c.audit(d,'nova_customers')
    validate_columns(d,['Customer_ID','Churn_Flag','Estimated_CLV'],key='Customer_ID')
    X=d.drop(columns=['Customer_ID','Churn_Flag','Estimated_CLV']);y=d.Churn_Flag
    tr,va,te=stratified_split(y,c.SEED)
    model,selected,val,_=_fit_candidates(c,X,y,tr,va,selection='average_precision',calibrated=True)
    p=model.predict_proba(X.iloc[te])[:,1]
    churn,provenance,fold=honest_cohort_scores(model,X,y,tr,va,te,c.SEED)
    # CLV is an existing synthetic benchmark target, not realized cash flow.
    clv_models={'TrainMedian':DummyRegressor(strategy='median'),
        'Ridge':Pipeline([('prep',c.preprocessor(X)),('reg',Ridge(alpha=50))]),
        'RandomForest':Pipeline([('prep',c.preprocessor(X,False)),('reg',RandomForestRegressor(n_estimators=100,min_samples_leaf=6,random_state=c.SEED,n_jobs=2))])}
    clv_val={}
    for name,m in clv_models.items():
        m.fit(X.iloc[tr],d.Estimated_CLV.iloc[tr]);pred=m.predict(X.iloc[va])
        clv_val[name]={'mae':float(mean_absolute_error(d.Estimated_CLV.iloc[va],pred)),'r2':float(r2_score(d.Estimated_CLV.iloc[va],pred))}
    clv_selected=min(clv_val,key=lambda n:clv_val[n]['mae']);clv_model=clv_models[clv_selected]
    clv=np.empty(len(d));clv[tr]=cross_val_predict(clone(clv_model),X.iloc[tr],d.Estimated_CLV.iloc[tr],cv=KFold(3,shuffle=True,random_state=c.SEED),n_jobs=1)
    clv[va]=clv_model.predict(X.iloc[va]);clv[te]=clv_model.predict(X.iloc[te]);clv=np.maximum(clv,0)
    d['Predicted_Churn']=churn;d['Predicted_CLV']=clv;d['Value_at_Risk']=churn*clv
    d['Score_Provenance']=provenance;d['Training_OOF_Fold']=fold
    cut_p=float(np.median(churn[tr]));cut_v=float(np.median(clv[tr]))
    d['Segment']=np.select([(clv>=cut_v)&(churn>=cut_p),(clv>=cut_v),(churn>=cut_p)],
        ['Priority retention','Protect','Low-cost intervention'],default='Maintain')
    # Gate is based on validation only, not the known test results.
    informative=(selected!='TrainPrior' and val[selected]['roc_auc']>=.60 and
        val[selected]['average_precision']>=1.2*val['TrainPrior']['average_precision'])
    priority_score=d.Value_at_Risk if informative else d.Predicted_CLV
    order=pd.DataFrame({'score':priority_score,'id':d.Customer_ID}).sort_values(['score','id'],ascending=[False,True]).index
    ranks=pd.Series(np.arange(1,len(d)+1),index=order);d['Contact_Priority']=ranks.reindex(d.index).astype(int)
    d['Contact_Top_1000']=d.Contact_Priority<=min(1000,len(d))
    d['Targeting_Method']='Churn times CLV experiment' if informative else 'CLV only controlled experiment'
    d['Eligibility_Status']='Retrospective pre-outcome cohort assumption; current active status unverified'
    d[['Customer_ID','Predicted_Churn','Predicted_CLV','Value_at_Risk','Segment','Contact_Priority','Contact_Top_1000','Targeting_Method','Score_Provenance','Training_OOF_Fold','Eligibility_Status']].sort_values('Contact_Priority').to_csv(c.OUT/'m4_customer_retention_rank.csv',index=False)
    _save_eval(c,'m4',d,['Customer_ID'],y,p,te)
    value_test=pd.DataFrame({'Customer_ID':d.Customer_ID.iloc[te],'Observed_Synthetic_CLV':d.Estimated_CLV.iloc[te],
                            'Predicted_CLV':clv[te],'Score_Provenance':'test_evaluation'})
    value_test.to_csv(c.OUT/'m4_clv_test_predictions.csv',index=False)
    top_n=max(1,int(.2*len(te)))
    chosen_test=np.argsort(-p,kind='stable')[:top_n]
    capture=float(y.iloc[te].to_numpy()[chosen_test].sum()/max(1,y.iloc[te].sum()))
    c.plot_bar(d.Segment.value_counts().index,d.Segment.value_counts().values,'Retrospective retention segments','m4_segments.png',15)
    joblib.dump(model,c.MODELS/'m4_churn_model.joblib');joblib.dump(clv_model,c.MODELS/'m4_clv_model.joblib')
    c.results['modules']['4']={'title':'Customer analytics','rows':len(d),'observed_churn_rate':float(y.mean()),
        'churn_model':selected,'churn_validation':val,'churn_test':binary_metrics(y.iloc[te],p),
        'churn_test_auc_interval':bootstrap_auc(y.iloc[te],p),
        'churn_calibration':'Unweighted models and train-only 3-fold sigmoid-calibrated logistic candidate compared; validation not used for fitting calibration',
        'splits':_split_record(d,y,tr,va,te),'clv_models_validation':clv_val,'clv_selected':clv_selected,
        'clv_test_mae':float(mean_absolute_error(d.Estimated_CLV.iloc[te],clv[te])),
        'clv_test_r2':float(r2_score(d.Estimated_CLV.iloc[te],clv[te])),
        'churn_targeting_gate_passed':bool(informative),'targeting_method':d.Targeting_Method.iloc[0],
        'top1000_avg_churn_score':float(d.loc[d.Contact_Top_1000,'Predicted_Churn'].mean()),
        'top1000_value_at_risk_units':float(d.loc[d.Contact_Top_1000,'Value_at_Risk'].sum()),
        'top1000_count':int(d.Contact_Top_1000.sum()),'test_top20pct_churn_capture':capture,
        'segments':d.Segment.value_counts().to_dict(),'decision_status':'Limited randomized value-focused contact experiment; no demonstrated retention uplift',
        'assumptions':['Estimated_CLV is a supplied synthetic benchmark of unknown horizon, not audited realized lifetime profit. Near-perfect prediction may reveal the data generator.',
        'No quote/snapshot date or current active-customer status exists; the contact list demonstrates an assumed pre-outcome historical cohort and must not be sent as a live campaign.',
        'Current churn labels never determine eligibility or ranking. Model score times CLV is an expected-value proxy, not causal retention benefit.',
        'Churn targeting requires validation AUC at least .60 and AP at least 1.2 times the prior baseline. Otherwise use CLV-only prioritization for a randomized controlled experiment.',
        'Median segment cutoffs are learned from cross-fitted training scores; test and validation cutoffs do not determine segmentation.',
        'Exactly 1000 records are ranked deterministically with Customer_ID breaking ties. No outreach is sent by this code.',
        'Customer analytics identifiers do not join to the loan/transaction ID range; integration is at Board policy level, not person-level linkage.']}
    c.save()
