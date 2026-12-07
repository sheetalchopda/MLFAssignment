# NovaFin — Calculated-risk review (Modules 1–4 and 8)

This standalone research extension reassesses the original reviewed NovaFin submission under a staged risk-taking policy. It does not replace the submission or authorize live investments. It uses supplied synthetic data and previously examined validation/holdout splits. The new model candidate menus and operating policies are evaluated retrospectively; independent prospective evidence is still necessary. All monetary amounts are in source units unless explicitly stated as INR in the fraud cost assumptions or board capital envelopes.

## Reproduce

Tested with Python 3.13.5, numpy 2.3.5, pandas 2.2.3, scipy 1.17.0, scikit-learn 1.8.0, xgboost 3.1.3, joblib 1.5.3, and matplotlib 3.10.8. Use these versions to read the included baseline model objects. Only load model files you trust.

From the extracted `NovaFin_Calculated_Risk_Review` folder:

```bash
python -m pip install -r requirements.txt
python src/review.py
python src/additional_diagnostics.py
python -m unittest discover -s tests -v
```

The entry point is `src/review.py`; copied baseline helpers `run_analysis.py`, `ml_utils.py`, and `risk_modules.py` provide existing preprocessing and finance utilities. Do not run the original complete-project orchestrator here: other modules are intentionally not packaged. `baseline/` contains the original reviewed predictions/model artifacts, the results JSON, and the HFT revision's provisional capital ledger. `data/` contains the original five relevant datasets. `outputs/` contains 20 CSV tables and a summary JSON. `Review_Guide.html` explains model selection, comparative results, risk assumptions, and conditional release gates. `test_results.txt` records nine successful verification checks.

## Main decisions

- **Module 1:** retain the historical-success prior; five low/medium-risk and two high-risk candidates have positive expected NPV only in the original optimistic scenario. Verify cost periodicity, revenue assumptions, investment duration, and phase-specific economics before staged funding; no new corporate-project envelope is invented.
- **Module 2:** retain calibrated logistic regression; test an expansion tier for previously reviewed loans with PD at most 15%, stressed ECL/EAD at most 7%, collateral coverage at least 40%, and no original reject. Retain original approvals in comparison; independently apply stress and positive-margin screening to new lending. The 20% alternative is a sensitivity, not a recommended automatic cutoff. PD horizon and realized loss timing are not known.
- **Module 3:** choose calibrated XGBoost based on validation operational cost under 75% fraud prevention, INR 500 per alert and a validation alert-rate limit of 10%. The selected cutoff is 0.03996139. Retain original Random Forest for comparison. No automatic blocking; test alert rate is not guaranteed by the validation constraint, and outcomes assume investigator effectiveness and cost rather than observed intervention results.
- **Module 4:** retain the existing churn model for diagnostics; validation AUC gate remains unmet and test AUC is below chance. No evidence of reliable churn targeting or intervention uplift. Test inexpensive randomized offers only in a verified eligible population. CLV is a synthetic benchmark, not realized profit.
- **Module 8:** Black–Scholes remains selected by validation MAE. Relative-residual and implied-volatility adjustment models do not improve it. Use full repricing, delta and vega stress and illustrative protective puts to examine risk reduction. Quote time, contract multipliers, funding, transaction costs and actual positions are not supplied. Out-of-bounds quotes are retained in the evaluation; implied volatility is available only for admissible strict-bound observations (up to volatility 5.0). Pointwise bounds do not prove a globally arbitrage-free surface.
- **Module 9:** keep the latest provisional INR 1,000 crore business envelopes (HFT INR 10 crore, liquidity INR 260 crore). Add illustrative conditional initial-stage caps totalling INR 58.1 crore, with INR 941.9 crore remaining within the envelopes and INR 0 automatically released to live risk. These are proposed governance limits, not calculated capital requirements or actual authorizations. HFT's INR 3 crore stage cap comprises INR 1 crore data/validation and INR 2 crore conditional live pilot. Treasury must validate the proposed liquidity transfer. The derivative INR 5 crore cap is for hedging premium/margin, not a notional position or speculative strategy. Module 1 diligence is subject to the relevant owner's budget; it is not a separate additive lending allocation.

The core submission report and presentation have not been replaced during this review. The new research, release gates and final envelope choices should be reconciled in the final submission after review.
