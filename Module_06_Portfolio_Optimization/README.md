# Module 6: Portfolio Optimization

Submission numbering: Module 6; original capstone analysis identifier: 6.

This folder includes the module's original input dataset where applicable, generated output CSVs, charts, models, a module-specific notebook, and the decision/presentation guide. Full supporting Python code and regression tests are in the package-level `src/` and `tests/` directories. The module notebooks import that shared source, instead of providing divergent duplicate implementations.

To reproduce from the extracted `GroupX_Code` folder:

    python -m pip install -r requirements.txt
    python src/run_analysis.py --modules 5-6

Module 5 and Module 6 share one `5-6` execution stage, which trains forecasts and backtests portfolios together. The Integrated Capital Allocation stage requires all preceding results; run `--modules all` before attempting Module 9 by itself. The module-specific notebooks reference this same code.

Do not interpret generated outputs as production-valid forecasts. Synthetic datasets and documented data-quality constraints apply.


## Supplementary explicit diversification audit (reviewed after initial submission)

The original covariance-aware optimizer limits a single stock's target weight to 35%,
but **does not restrict sectors** or require a minimum effective number of positions.
The original 58 target rebalances include as much as 70% sector exposure for
Markowitz and 44.9% for the ML strategy, despite the per-stock limit.

Use the added `module6_diversification_audit.py` to explore a tighter policy,
without overwriting the original model outputs:

    python Module_06_Portfolio_Optimization/module6_diversification_audit.py --project . --output Module_06_Portfolio_Optimization/diversification_outputs
    python -m unittest Module_06_Portfolio_Optimization/test_diversification.py -v

The *illustrative* new policy uses a 20% per-stock target limit, 30% sector
limit, and effective-holdings minimum of eight. All constraints are checked at
**rebalance target**; actual holdings drift between trades. The new CSVs and
`Module_06_Diversification_Study_Guide.html` explain the comparison and math.
The new policy was designed after inspecting the original test results, so its
performance must not be presented as independently validated or production-ready.
The main report and PPT still discuss the original strategies; this section
is additional exploratory analysis for viva preparation.
