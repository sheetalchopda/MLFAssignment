# NovaFin — Modules 5 and 6: cost-aware forecasting and risk extension

**Research supplement, not a production recommendation or a replacement of the nine-module submission.** Uses the original synthetic market panel and the previously examined backtest. The unchanged holdout is repeatedly studied; no new independent data are available. All new variants are reported, and the model gate remains unpassed. No external macro/news records were added. The source OHLC and shared macro fields remain inconsistent and are excluded.

## Reproduce

From this folder after extracting the archive:

```bash
python -m pip install -r requirements.txt
python turnover_risk_upgrade.py --output rerun
python -m unittest test_upgrade -v
```

The tests validate the bundled `outputs/`; rerun outputs are separate. The notebook `NovaFin_M5_M6_Turnover_Risk.ipynb` is an alternative interactive entry point. `Module_05_Forecasting_Study_Guide.html` and `Module_06_Portfolio_Study_Guide.html` work offline. `baseline/` preserves the prior rank-aware research outputs and original rebalance schedule. The imported previous scripts supply features, accounting and forecast-assessment helpers. GitHub-inspired helper attribution is preserved in its source docstring. There is no need for a paid API or the `arch` package; GARCH is estimated in SciPy.

## Methods

- Compare 5-, 10-, 20-session forward returns after a one-session execution delay, on common evaluation dates. Train relative Ridge with 46 numerical predictors (23 engineered and 23 contemporaneous cross-sectional ranks) plus ticker/sector. Add 20 numerical regime features/interactions to the challenger. Regimes use an equal-weight close-return proxy, not external macro data. Fixed train-only 75th percentile of rolling 20-session proxy volatility defines high volatility. Other regimes are positive/negative 20-session proxy trend.
- Refit every 21 signal sessions using the previous 504 eligible dates. Training labels must have ended strictly before the refit. Keep forecasts for later trading dates even if long-horizon outcomes are not observable by dataset end; these are excluded from forecast metrics. Five-day-scaled longer forecasts use the approximation `5/h * predicted cumulative return`.
- Forecast gate: validation mean daily rank IC > .03, positive top-three-minus-bottom-three spread and MAE <= the horizon-specific training mean. None passes; 20D regime Ridge is the highest-validation-IC **research challenger**, not an approved replacement. Do not select a model from its test return.
- Constrained mean-variance objective: predicted holding return minus 4 times variance minus turnover penalty (gamma × 10 bps × gross target weight change from signal-close holdings). Long-only, weights sum to one, 20% stock maximum, 30% sector maximum, at least eight effective holdings (HHI <= 1/8). Caps apply at execution/rebalance, not continuously. Cost penalty is an approximation of traded notional; actual accounting solves the exact self-financing cost equation at execution. Entry and liquidation fees included.
- Validation grid: gamma {1,2,4}, utility hurdle {0,2,5} bps. Choose highest validation Sharpe, then lower turnover/hurdle. Selected gamma=1 and hurdle=2 bps using 5D adaptive relative Ridge and sample covariance. Hold existing shares when feasible and incremental net utility is below the hurdle. A risk-only repair to fixed sector-neutral weights is allowed if observed execution-close drift violates limits. No forecasts use next-close prices.
- Compare 60-session sample covariance, Ledoit-Wolf shrinkage, and GARCH(1,1) diagonal variance with shrunk correlations. GARCH Gaussian QMLE on 504 prior daily returns, refit at least 21 sessions apart, update with observed returns through signal close. Forecast sum of conditional variance for holding days t+2..t+6. Parameters constrained to positive omega, nonnegative alpha/beta, alpha+beta<=.995; variance fallback if fit fails. Use QLIKE and MAE of summed squared returns as risk diagnostics.
- Black-Litterman posterior return mean: sector-neutral proxy prior (not market-cap equilibrium), risk aversion delta=2.5, tau=.05, identity views; diagonal view uncertainty from validation per-ticker forecast residual MSE. Test only: validation comparison omitted because validation residuals calibrate view confidence. Same shrunk covariance for allocation; not full posterior covariance. In this run the method effectively suppresses trading; not evidence of predictive skill.
- Additional matched ablations and 20-session holding-period sensitivity added after initial retrospective test comparison. These are diagnostics, not a new model-selection exercise. Scale five-session means/variances to actual holding length for longer intervals, final partial interval retained. All portfolios share 290 daily test observations, original five-session strategy has 58 rebalances, longer-frequency variant has 15, fees unchanged. Equal weight is the original unconstrained benchmark (not subject to new sector cap).

## Results and limitations

- 20D regime-aware forecast with shrinkage and selected turnover/no-trade controls: 21.19% net return and Sharpe 1.67, vs equal weight 17.50% and 1.84. Annualized mean return difference 20-session circular block-bootstrap 95% interval spans zero (approximately -9.96 to +15.04 percentage points; not multiple-testing adjusted). Test forecast IC about -0.003 and MAE 2.30% higher than its constant baseline. The promising historical return is not evidence of reliable ranking or durable alpha.
- Matched 20D regime objective without turnover penalty: 16.15% net, 57.65% average gross turnover per rebalance; cost-aware version: 21.19%, 39.22%. Net effect includes changed holdings, not just saved costs. 20D relative model without regime interaction: 19.43% with same controls. Both beat equal weight on total return only, not Sharpe.
- Five-day adaptive Ridge plus cost penalty alone reduced turnover but net return deteriorated. GARCH did not beat shrinkage on variance QLIKE/MAE. The BL view-confidence approach had 57/58 no-trade decisions (entry only, plus final liquidation) and 15.74% net return. Longer holding frequency underperformed; 20D regime forecast/20-session holding earned 8.05%, versus 21.19% for five-session reviews.
- 11,419 inconsistent OHLC rows; all 1,457 dates have conflicting shared macro values. Close/volume/ticker/sector only. Regime is a price-based proxy, not verified external events. No source/market-impact/dividend/slippage validation. No live allocation recommendation. No change to the integrated capital allocation release gate, previous report or presentation.

## Evidence

`outputs/design.json` records decisions and data-quality diagnostics. `forecast_horizons.csv`, `forecast_predictions.csv`, `forecast_refit_audit.csv`, `regime_diagnostics.csv`, `rebalance_signal_diagnostics.csv` explain Module 5. `risk_forecast_comparison.csv`, `garch_refit_audit.csv`, `variance_predictions.csv`, `validation_policy_grid.csv`, `portfolio_comparison.csv`, `rebalance_audit.csv`, `weights.csv`, `daily_returns.csv`, and `paired_bootstrap.csv` explain Module 6. `run.log` and `test.log` contain execution and verification logs. `reproduction_check.txt` documents the standalone rerun.
