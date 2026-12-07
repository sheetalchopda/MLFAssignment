"""Validation, financial calculations and exact additive explanations.

Pure helpers are deliberately testable independently of expensive model fitting.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
    precision_score, recall_score, f1_score, confusion_matrix, log_loss)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.base import clone


def validate_columns(frame, required, key=None):
    missing = sorted(set(required) - set(frame))
    if missing: raise ValueError(f'Missing required columns: {missing}')
    if key and (frame[key].isna().any() or frame[key].duplicated().any()):
        raise ValueError(f'{key} must be nonmissing and unique for this row split')


def validate_binary(y):
    a = np.asarray(y)
    if pd.isna(a).any() or not set(np.unique(a)).issubset({0,1}):
        raise ValueError('Target must contain only nonmissing binary 0/1 labels')
    if len(np.unique(a)) != 2: raise ValueError('Training data require both binary classes')


def stratified_split(y, seed=42):
    validate_binary(y)
    idx = np.arange(len(y))
    tr, rem = train_test_split(idx, test_size=.4, stratify=y, random_state=seed)
    va, te = train_test_split(rem, test_size=.5, stratify=np.asarray(y)[rem], random_state=seed)
    validate_splits(tr, va, te)
    return tr, va, te


def validate_splits(*parts):
    for i, a in enumerate(parts):
        if len(a)==0: raise ValueError('Empty split')
        if len(np.unique(a)) != len(a): raise ValueError('Repeated row within partition')
        for b in parts[i+1:]:
            if np.intersect1d(a,b).size: raise ValueError('Overlapping data partitions')


def whole_date_split(times, proportions=(.6,.8)):
    dates = pd.to_datetime(times).dt.normalize()
    unique = np.sort(dates.unique())
    a,b = [int(len(unique)*v) for v in proportions]
    if not 0<a<b<len(unique): raise ValueError('Too few dates to split')
    parts = tuple(np.flatnonzero(dates.isin(v)) for v in [unique[:a],unique[a:b],unique[b:]])
    validate_splits(*parts)
    return parts


def binary_metrics(y, p, threshold=.5):
    raw_y=np.asarray(y)
    if pd.isna(raw_y).any() or not set(np.unique(raw_y)).issubset({0,1}):
        raise ValueError('Evaluation labels must be binary 0/1')
    y,p = raw_y.astype(int),np.asarray(p,dtype=float)
    if len(y)==0 or len(y)!=len(p) or not np.isfinite(p).all() or ((p<0)|(p>1)).any():
        raise ValueError('Probabilities must align and be finite within [0,1]')
    if not np.isfinite(threshold): raise ValueError('Threshold must be finite')
    pred = (p >= threshold).astype(int)
    tn,fp,fn,tp = confusion_matrix(y,pred,labels=[0,1]).ravel()
    ap = float(average_precision_score(y,p)) if y.sum() else 0.0
    return {'roc_auc':float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None,
        'average_precision':ap,'pr_auc':ap,'brier':float(brier_score_loss(y,p)),
        'log_loss':float(log_loss(y,np.c_[1-p,p],labels=[0,1])),
        'precision':float(precision_score(y,pred,zero_division=0)),
        'recall':float(recall_score(y,pred,zero_division=0)),
        'f1':float(f1_score(y,pred,zero_division=0)),
        'n':len(y),'positive_count':int(y.sum()),'positive_rate':float(y.mean()),
        'threshold':float(threshold),'alerts':int(pred.sum()),
        'confusion':{'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}}


def bootstrap_auc(y,p,seed=42,n_boot=300):
    """Stratified row bootstrap, conditional on fixed model and original sample.

    Not suitable as iid uncertainty for temporal or clustered outcomes.
    """
    y,p=np.asarray(y),np.asarray(p)
    zero,one=np.where(y==0)[0],np.where(y==1)[0]
    if not len(zero) or not len(one): return None
    rg=np.random.default_rng(seed);values=[]
    for _ in range(n_boot):
        ix=np.r_[rg.choice(zero,len(zero),True),rg.choice(one,len(one),True)]
        values.append(roc_auc_score(y[ix],p[ix]))
    lo,hi=np.quantile(values,[.025,.975])
    return {'lower':float(lo),'upper':float(hi),'replicates':n_boot,
            'method':'95% stratified row-bootstrap interval conditional on fixed fitted model; excludes model-selection uncertainty'}


def calibration_table(y,p,bins=8):
    frame=pd.DataFrame({'actual':np.asarray(y),'probability':np.asarray(p)})
    if frame.probability.nunique()<2:
        return [{'mean_probability':float(frame.probability.mean()),'observed_rate':float(frame.actual.mean()),'n':len(frame)}]
    frame['bin']=pd.qcut(frame.probability,q=bins,duplicates='drop')
    return frame.groupby('bin',observed=True).agg(mean_probability=('probability','mean'),
        observed_rate=('actual','mean'),n=('actual','size')).reset_index(drop=True).to_dict('records')


def optimal_cost_threshold(y,p,miss_cost=10000.,false_cost=500.):
    """Exact cost minimum over distinct score cutoffs, including none and all.

    Ties choose fewer alerts. This selector must only receive validation data.
    """
    raw_y=np.asarray(y)
    if pd.isna(raw_y).any() or not set(np.unique(raw_y)).issubset({0,1}):
        raise ValueError('Threshold labels must be binary 0/1')
    y,p=raw_y.astype(int),np.asarray(p,float)
    if len(y)==0 or len(p)!=len(y) or not np.isfinite(p).all() or ((p<0)|(p>1)).any():
        raise ValueError('Invalid threshold sample')
    if not np.isfinite([miss_cost,false_cost]).all() or miss_cost<0 or false_cost<0:
        raise ValueError('Costs must be finite and nonnegative')
    order=np.argsort(-p,kind='stable');scores=p[order];labels=y[order]
    endpoints=np.r_[np.flatnonzero(scores[:-1]!=scores[1:]),len(scores)-1]
    cum_tp=np.cumsum(labels)[endpoints];n= endpoints+1;fp=n-cum_tp;fn=y.sum()-cum_tp
    thresholds=np.r_[np.nextafter(float(scores[0]),np.inf),scores[endpoints]]
    costs=np.r_[miss_cost*y.sum(),miss_cost*fn+false_cost*fp]
    alerts=np.r_[0,n]
    best=np.lexsort((alerts,costs))[0]
    candidates=pd.DataFrame({'threshold':thresholds,'cost':costs,'alerts':alerts})
    return float(thresholds[best]),candidates


def operational_cost(y,p,threshold,miss_cost=10000.,false_cost=500.):
    m=binary_metrics(y,p,threshold)['confusion']
    return float(miss_cost*m['fn']+false_cost*m['fp'])


def honest_cohort_scores(estimator,X,y,tr,va,te,seed=42):
    """Training-fold scores plus validation/test predictions from frozen model.

    No row's label is used to fit its score. Model choice still uses validation,
    so only the marked test slice is suitable for held-out evaluation.
    """
    validate_splits(tr,va,te)
    assigned=np.concatenate([np.asarray(v) for v in (tr,va,te)])
    if not np.array_equal(np.sort(assigned),np.arange(len(y))):
        raise ValueError('Cohort partitions must cover each positional row exactly once')
    scores=np.empty(len(y));folds=np.full(len(y),-1,dtype=int)
    cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=seed)
    scores[tr]=cross_val_predict(clone(estimator),X.iloc[tr],y.iloc[tr],cv=cv,method='predict_proba',n_jobs=1)[:,1]
    for fold,(_,hold) in enumerate(cv.split(X.iloc[tr],y.iloc[tr])): folds[np.asarray(tr)[hold]]=fold
    scores[va]=estimator.predict_proba(X.iloc[va])[:,1]
    scores[te]=estimator.predict_proba(X.iloc[te])[:,1]
    provenance=np.empty(len(y),dtype=object)
    provenance[tr]='training_cross_fit';provenance[va]='validation_selection';provenance[te]='test_evaluation'
    return scores,provenance,folds


def scenario_npv(investment,revenues,annual_cost,discount,success_probability,salvage=.35):
    """3-year scenario cash flow, salvage paid only at end of year 3 on failure."""
    investment=np.asarray(investment,float);revenues=np.asarray(revenues,float)
    cost=np.asarray(annual_cost,float);r=np.asarray(discount,float);p=np.asarray(success_probability,float)
    if not all(np.isfinite(v).all() for v in (investment,revenues,cost,r,p)) or not np.isfinite(salvage):
        raise ValueError('NPV assumptions must be finite')
    if (investment<0).any() or (r<=-1).any() or ((p<0)|(p>1)).any() or not 0<=salvage<=1:
        raise ValueError('Invalid NPV assumptions')
    if revenues.shape[-1]!=3: raise ValueError('Exactly three annual revenue columns are required')
    cf=revenues-cost[...,None]
    success=(cf/(1+r[...,None])**np.arange(1,4)).sum(axis=-1)-investment
    failure=-investment+salvage*investment/(1+r)**3
    return success,failure,p*success+(1-p)*failure


def ecl_values(pd_values,loan,collateral,recovery=.7):
    p=np.asarray(pd_values,float);ead=np.asarray(loan,float);col=np.asarray(collateral,float)
    if not np.isfinite(np.r_[p,ead,col]).all() or ((p<0)|(p>1)).any() or (ead<=0).any() or (col<0).any():
        raise ValueError('ECL needs valid probabilities, positive exposure and nonnegative collateral')
    if not 0<=recovery<=1: raise ValueError('Recovery haircut must be within [0,1]')
    lgd=np.clip(1-recovery*col/ead,.1,.9)
    return lgd,p*lgd*ead


def linear_logodds_shap(pipeline,background,observations):
    """Exact interventional SHAP of selected logistic log-odds.

    Under independent feature masking, phi_j = beta_j * (x_j - E[X_j]).
    Explains log-odds, not probability; ignores dependencies and is not causal.
    See official shap.LinearExplainer documentation for this closed form.
    """
    prep=pipeline.named_steps['prep'];model=pipeline.named_steps['clf']
    if not hasattr(model,'coef_'): raise TypeError('Closed-form SHAP requires a linear classifier')
    base_X=prep.transform(background);eval_X=prep.transform(observations)
    mean=np.asarray(base_X).mean(axis=0);coef=np.asarray(model.coef_[0])
    phi=(np.asarray(eval_X)-mean)*coef
    expected=float(model.intercept_[0]+mean@coef)
    reconstructed=expected+phi.sum(axis=1)
    actual=pipeline.decision_function(observations)
    error=float(np.max(np.abs(reconstructed-actual)))
    if error>1e-8: raise AssertionError('SHAP log-odds additivity failed')
    return phi,expected,list(prep.get_feature_names_out()),error
