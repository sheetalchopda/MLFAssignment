# HISTORICAL BASELINE (PRE-ENHANCEMENT) - NOT THE CURRENT CAPITAL DECISION

**Current Module 9 allocation: INR 10 crore to HFT (1 research, 2 conditional pilot, 7 future reserve); INR 260 crore liquidity.** The original HFT=0 and liquidity=270 values discussed below are historical research baselines, superseded by the final ledger `Proposed_Staged_Board_Allocation_INR_crore.csv`. No HFT live trading is automatically authorized.

# NovaFin version 2 review and decision changes

Reviewed on 21 November 2026. This version updates the executable analysis, notebook, fitted artifacts, output tables, charts, integrated report, Board presentation, module decision guides, code guide and presentation playbook together.

The supplied requirement document and all eight source datasets are preserved. `outputs/results.json` is the authoritative revised numerical summary. `review/previous_results.json` records the earlier summary for audit only; it must not be used to regenerate the revised report.

## What changed in the conclusion

The earlier project sometimes treated the best available ML candidate as evidence that ML created business value. The revised project includes simple baselines, aligns predictions with the information available at a decision, and separates research results from authority to deploy capital. A baseline can win. A model can rank risk without establishing a profitable intervention. A positive simulated return can coexist with insufficient execution evidence.

| Module | Revised evidence | Decision now supported |
|---|---|---|
| 1 Initiatives | Prior baseline wins validation; zero positive base-case expected NPVs; seven positive optimistic scenarios | 173 Reject, 7 Review, 0 Fund; assumptions and risk gates determine the next review |
| 2 Credit | Calibrated logistic selected by validation Brier loss; test ROC-AUC 0.7553 and average precision 0.4462 | Conditional underwriting pilot with assumed loss severity; offered rate excluded from primary features |
| 3 Fraud | Validation-selected threshold gives INR 956,500 cost versus INR 1,430,000 for no alerts in the later evaluation period | Pilot an investigation queue; 523 alerts catch 70 of 143 labelled frauds |
| 4 Customers | Churn test AUC 0.4153, with a wide interval including chance; validation gate fails | CLV-only controlled experiment for the historical 1,000-contact demonstration |
| 5 Equity forecasting | Training-mean baseline MAE 0.031471 versus Ridge 0.031560; challenger rank correlation -0.02259 | No demonstrated ML forecast advantage; keep the ML candidate as a labelled research challenger |
| 6 Portfolios | Equal-weight net return 17.50%, historical Markowitz 16.44%, ML-optimized 11.96% over 290 simulated sessions at 10 bp costs | Equal weighting is the research reference; inconsistent source prices block risk deployment |
| 7 Liquidity, supplementary | Training-median test MAE 371.82 versus Ridge 379.81 and persistence 507.12, in source units | Use the simple baseline for the forecast demonstration and keep stress-management controls |
| 9 HFT | Test macro F1 0.4400; positive event proxy, but only four test days and inadequate execution data | No live trading; HFT budget remains zero |
| 10 Options | Black-Scholes test MAE 5.8097 in source price units; residual models do not improve validation | Retain the analytical benchmark with bounded residual challengers, explicit Greek units and quote checks |
| 11 Allocation | INR 1,000 crore illustrative envelope; no comparable estimated marginal returns across businesses | Conditional allocations, INR 90 crore equity hold, and zero automatic risk release |

These figures are regenerated outputs of the supplied synthetic teaching data. They do not establish future returns, a calibrated default horizon, incremental retention, or realized execution performance.

## 1. Evaluation, calibration and explanation

**Separated score provenance.** Previously, a full-dataset score export could mix predictions for training rows with predictions for held-out rows without making that distinction clear. Revised initiative, credit and customer exports label the partition and score provenance. Training records use three-fold cross-fitted scores; each row is scored by a fold model that excluded that row. Validation scores remain development evidence because they influence model selection. Final evaluation predictions come from the selected model fitted without final evaluation labels.

**Added appropriate baselines.** A train-prior classifier competes with supervised classifiers. Zero/mean return baselines compete with equity regressors. Training mean, median and persistence compete with liquidity forecasts. The constant candidate wins Modules 1, 5 and 7. A high score relative to a weak comparator is no longer presented as proof of ML value.

**Specified probability quality and calibration.** Credit selection uses validation Brier loss, alongside AUC, average precision, calibration bins and log loss. The calibrated and uncalibrated logistic credit candidates have nearly identical validation Brier losses: 0.142711 and 0.142732. The small difference is a selection result, not strong evidence that calibration materially improved the business. In fraud, probability calibration uses a later part of the training dates; validation and evaluation dates remain later still. Inverse class weighting is no longer confused with a naturally calibrated probability.

**Explained the selected model.** Attribution exports now refer to the actual selected estimator. An uncalibrated linear logistic model uses exact independent-mask SHAP on the log-odds scale. The calibrated credit champion uses approximate interventional permutation SHAP on the probability scale, with 32 permutations and training-background samples for 60 evaluation examples. Additive reconstruction is checked. A constant prior has zero feature contributions. The explanations are model descriptions, not causal effects; correlated inputs and finite Monte Carlo samples limit their interpretation.

**Named metrics precisely.** `average_precision` is the reported precision-recall summary. A legacy `pr_auc` JSON alias is retained for compatibility and explicitly defined as the same average-precision calculation, not a trapezoidal area. AUC confidence intervals use fixed-model stratified row resampling where appropriate; they do not include all development or population uncertainty.

**Acknowledged the reused evidence.** These files and holdouts were examined in the original work. This release is retrospective re-evaluation after code corrections. No new blind test, prospective trial or external validation is claimed. Changes in protocol also mean several before/after metrics are not directly comparable.

## 2. Initiative finance and credit

The initiative calculation now discounts each of the three annual net cash flows. The assumed 35% failure salvage is received at the end of year 3 and is discounted accordingly. The scenario calculator validates its inputs. Base, adverse and optimistic expected NPVs are shown separately; sensitivity assumptions are not described as probability confidence bounds.

The funding gate requires positive base and adverse expected NPV, predicted success of at least 0.65, a Low or Medium risk rating, and validation AUC of at least 0.60 from a nonconstant model. The prior baseline has no ranking ability and fails the model gate. All 180 base-case expected NPVs are nonpositive. Seven proposals become positive under the optimistic scenario, giving **7 Review and 173 Reject**. The previous export contained one Fund, 128 Review and 51 Reject. That is a material policy change caused by corrected finance assumptions and an explicit evidence gate, not proof that the underlying businesses changed.

Credit modeling excludes offered `Interest_Rate` because the source does not establish that it precedes underwriting. With-rate and no-rate logistic results remain a labelled diagnostic. The selected probability is linked to an assumed ECL calculation: PD times LGD times original loan amount. Collateral realization is 70% in the base case, with 50% and 90% sensitivity cases and LGD clipped between 10% and 90%.

The cohort ECL/EAD ratio is 5.8581%. This is a scenario under supplied labels and loss assumptions, not an independently validated IFRS 9 estimate. Loan amount is used as a proxy for exposure; default horizon, balance dynamics and a matched recovery history are unavailable. The approximate test AUC changes from 0.7549 to 0.7553; this is not a material accuracy improvement. The stronger result of the review is more defensible timing, provenance, probability assessment and explanation.

## 3. Fraud and customer actions

Fraud now splits whole dates rather than splitting a date across periods. Both model and operating threshold are selected by validation cost, using the brief's INR 10,000 per missed fraud and INR 500 per false positive. The search evaluates every distinct score cutoff and includes the no-alert and all-alert policies. Equal-cost ties prefer fewer alerts. Isolation Forest is fitted without fraud labels and compared at a validation-matched alert budget.

The revised later period has 5,981 transactions and 143 fraud labels. At threshold 0.037112, the supervised queue has 70 true positives, 453 false positives and 73 false negatives:

`73 × INR 10,000 + 453 × INR 500 = INR 956,500`.

Never alerting costs INR 1,430,000, so simulated cost savings are INR 473,500, or 33.11%. The older cost of INR 994,500 used 6,000 records and 144 frauds. Do not describe their difference as a like-for-like treatment effect. Date-level resampling and alternative false-positive/false-negative cost scenarios are provided. The brief's cost rule omits investigation cost for true positives and assumes perfect label availability; a real queue would need richer operational assumptions.

For customer retention, the final churn AUC is 0.4153 on only 18 positive labels, with an approximate 95% interval from 0.2754 to 0.5712. The evidence does not establish predictive value; it also does not prove a stable inverse relationship. The predetermined validation gate fails. Consequently, churn probabilities no longer control the recommended contact order. The 1,000-contact demonstration ranks predicted CLV, with deterministic ID tie-breaking, and requires a controlled experiment before claiming incremental retention value.

The four requested risk/value segments remain available as descriptive groupings. Actual churn labels are not used as a live eligibility filter. Estimated_CLV is a supplied synthetic target, so its regression R-squared of 0.9998 is not evidence of realized lifetime revenue or campaign uplift. Analytics-customer IDs do not overlap the loan and transaction customer-ID sets; no unsupported cross-business customer join is constructed.

## 4. Equity, portfolio accounting and liquidity

The market audit detects 11,419 inconsistent OHLC rows out of 21,855. All 1,457 dates have different values across tickers for fields presented as shared market/macro variables. The code records those problems, excludes the suspect shared fields, and rebuilds return, momentum and volatility from past closing prices. It does not silently repair prices or treat this workaround as proof that all closes are reliable.

The forecast timing is explicit: observe the close at session t, execute at close t+1, and evaluate the return to close t+6. Six-session purges prevent overlapping target windows crossing development boundaries. The first 20 sessions provide indicator warm-up. A constant forecast has no meaningful cross-sectional ranking correlation; its rank IC is recorded as null. Ridge remains the labelled ML challenger for stock ranking and the required portfolio exercise even though the constant baseline wins the primary forecast comparison.

The portfolio simulator now keeps actual holdings, lets weights drift, trades to targets every five sessions and charges costs on gross traded buy and sell notional. Fees are self-financing and include initial purchase and final liquidation. The three main strategies use the same timing and cost conventions. The 35% concentration limit applies to rebalance targets; market moves can push weights above it between rebalances. Cost sensitivities use 0, 5, 10, 25 and 50 basis points. Audit tables expose target weights, drifted pre-trade weights, costs, turnover and daily net returns.

Historical daily 95% VaR and expected shortfall, drawdown, annualized volatility and Sharpe are reported. These are empirical research statistics. Sharpe assumes zero risk-free return and 252 sessions per year; it is not a guarantee or a regulatory capital calculation. Dependence-aware block resampling illustrates uncertainty. Given the source-data problems and lack of demonstrated ML advantage, the equity envelope is held pending stronger data and validation.

Liquidity is supplementary Module 7 because it appears in the supplied data and learning objectives but is not fully numbered in the brief. Next-day targets are purged at partition boundaries. The selected training median outperforms both Ridge and persistence on the final period. Coverage is left undefined when there is no positive funding need, avoiding an artificial denominator. Stress scenarios remain useful demonstrations, but source currency units and funding horizons are not documented, and the ratio is not presented as regulatory LCR.

## 5. HFT and options

The two HFT classifiers now use the same explicit set of contemporaneous predictors, including recomputed spread, imbalance, depth and microprice. Whole days define the data partitions. Threshold selection includes abstention and evaluates daily event-level economics including zero-return inactive events; it no longer rewards a policy solely for concentrating on a tiny selected subset.

The logistic and histogram-gradient-boosting validation macro F1 scores differ by only about 0.000011. This does not establish decisive superiority. The test proxy has 12,130 active signals among 23,898 events and a mean after assumed fees of approximately 1.5006 basis points per active signal. It is **not executable P&L**. The file has minute-resolution recorded timestamps, 95,915 rows share a stock/minute timestamp with another row, fills and queue position are unavailable, and only four test-day clusters support the uncertainty estimate. No annualization or compounded equity curve is claimed. Live HFT remains disallowed.

Options now validate numeric domains, use explicit maturity-zero and volatility-zero limits, test put-call parity, and check Greeks against finite differences. Residual predictions are projected into pointwise European no-dividend price bounds. This is not a complete arbitrage-free volatility surface. The source has 359 quote violations under those assumptions, including 70 in the test subset; this may reflect synthetic-data or contract-specification issues rather than an executable arbitrage.

The Black-Scholes benchmark still wins model selection. Its test MAE is 5.8097 in source price units. An importable and serializable pricer is saved even when the analytical benchmark wins. Greeks explicitly belong to the analytical model. Both absolute-volatility vega and vega per one-percentage-point change are exported. For the illustrated 100-unit long put with delta -0.27381, the static delta-neutral hedge buys approximately 27.38 underlying units; dynamic hedging costs and future rebalancing remain outside the exercise.

## 6. Board allocation and release authority

The earlier illustrative allocations are retained to keep the strategic budget comparable: corporate lending 220, retail lending 160, digital/fraud 150, wealth 60, equity 90, liquidity 270 and derivatives 50, all in INR crore, with HFT zero. The amounts sum to INR 1,000 crore. They are managerial judgments under a risk appetite, not the solution of a fitted return-maximization problem.

Each row now has an explicit release status and rationale. Credit and fraud require controlled pilots, wealth requires an experiment, equity risk deployment is held, and derivatives require a validated hedge mandate. **Automatic risk release is zero.** Any unreleased allocation remains in cash or liquid reserves inside the same INR 1,000 crore total. It is not added again to the INR 270 crore treasury envelope. Source-scale ECL, CLV or NPV values are never mechanically converted into Board crore allocations.

## 7. Engineering and reproducibility

The old monolith is split into an orchestrator, shared ML/finance helpers, classification modules, market/liquidity modules and HFT/option modules. File access is explicit, imports do not start the analysis, output JSON is written atomically, and non-finite JSON metrics are rejected. Fitted artifacts, predictions, sensitivities and explanations are saved together. Source data and analysis code have SHA-256 fingerprints; partial reruns reject incompatible cached evidence and recalculate allocation when required.

Dependencies are pinned to the tested runtime. The portable notebook runs the same pipeline; no paid ML API is needed. The DOCX generator reads the revised results, while the editable PowerPoint has native tables/charts and speaker notes. Rebuilding the deck source requires the separately described OpenAI artifact-tool runtime; reading or editing the finished deck does not.

There are **45 passing regression tests**: 24 for classification and shared financial helpers, 9 for market/liquidity accounting, and 12 for HFT/option logic. They check real failure modes: row exclusion in cross-fitting, exact threshold search and ties, hand-calculated cost/NPV/ECL, invalid inputs, delayed target/purge boundaries, self-financing fees and drift, no-trade policy selection, option parity, Greek finite differences and a fresh-process serialized-pricer load. See `validation_tests.log`. `outputs/notebook_verification.json` records the independent notebook execution check.

## Presentation emphasis

For every module, explain six links: **available data → target and timing → baseline/model comparison → financial calculation → risk or limitation → decision and release gate**. Be ready to defend a simple baseline, distinguish ranking from calibration, state a Greek's units, explain why a backtest does not prove execution, and separate an allocated budget from permission to spend it. The separate module guides and viva playbook develop these questions with equations, worked examples and answers.

Method references: [scikit-learn leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html), [probability calibration](https://scikit-learn.org/stable/modules/calibration.html), [average precision definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html), and [linear interventional SHAP](https://shap.readthedocs.io/en/latest/generated/shap.LinearExplainer.html). Numerical statements above refer to the supplied data and the included revised outputs.
