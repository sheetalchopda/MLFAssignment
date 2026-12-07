# Module 9: Integrated Capital Allocation

Submission numbering: Module 9; original capstone analysis identifier: 11.

This folder includes the module's original input dataset where applicable, generated output CSVs, charts, models, a module-specific notebook, and the decision/presentation guide. Full supporting Python code and regression tests are in the package-level `src/` and `tests/` directories. The module notebooks import that shared source, instead of providing divergent duplicate implementations.

To reproduce from the extracted `GroupX_Code` folder:

    python -m pip install -r requirements.txt
    python src/run_analysis.py --modules 11

Module 5 and Module 6 share one `5-6` execution stage, which trains forecasts and backtests portfolios together. The Integrated Capital Allocation stage requires all preceding results; run `--modules all` before attempting Module 9 by itself. The module-specific notebooks reference this same code.

Do not interpret generated outputs as production-valid forecasts. Synthetic datasets and documented data-quality constraints apply.

Supplementary liquidity analysis (original Module 7) is included under `Supplementary_Liquidity/` and retained in the root results because it supports the reserve recommendation.
