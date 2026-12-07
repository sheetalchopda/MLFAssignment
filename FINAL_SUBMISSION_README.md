# Version 2 — 2 December 2026 (read this first)

What changed in v2. The analysis code and the submitted results are unchanged; `outputs/results.json` is byte-identical to v1.
- **New report and deck** (submitted separately): `GroupX_Report_v2.pdf` (with an editable `.docx`) and `GroupX_PPT_v2.pptx`. The v1 deck did not open in PowerPoint; v2 does. Both now cover EDA, SHAP, Isolation Forest vs supervised fraud detection, risk bands, the M4 2×2 segments and top-1,000 list, Traditional Markowitz with VaR/ES, Greeks, and a code guide.
- **Equities reframed.** The validation-selected ML portfolio (12.8% net, Sharpe 1.06) is reported ahead of the exploratory best-of-test 21.2%. Equal weight (Sharpe 1.84) is the recommended core.
- **Module 5 signal audit.** `tools/signal_audit.py` explains why ML cannot pick stocks on this data. The prices behave like independent random walks, and six algorithms with up to 39 features find no out-of-sample signal. It uses train + validation dates only; results are in `outputs/m5_signal_audit.json` (report Section 7.5, deck Appendix G).
- **Module 9 evidence.** `tools/allocation_evidence.py` links each envelope to its module output and computes first-stage expected loss (₹2.24 cr) and stress loss (₹13.41 cr). The allocation itself is unchanged.
- **Executed notebooks.** All nine `Module_0X_Analysis.ipynb` notebooks and `NovaFin_Complete_Analysis.ipynb` now contain outputs and charts.
- **Report figures are reproducible** with `tools/report_assets.py` (written to `report_assets/`). The documents can be rebuilt with `tools/build_report_v2.py` and `tools/build_deck_v2.py`.
- **Code guide.** `CODE_GUIDE.md` replaces the stale 21 November guide; `Code_and_Reproducibility_Guide.docx` is regenerated from it.
- **Study guides.** The nine `Module_0X_*/Final_Study_Guide.html` files and `Study_Guides_Index.html` now match v2: the equity framing, the Module 5 signal audit, the Module 9 stage-1 loss evidence, and cross-references to the v2 report, deck and notebooks. The standalone set, with the combined playbook, is `GroupX_Study_Guides_v2.zip`. Every guide explains its formulas, terms and thresholds in plain language, with worked examples recomputed from the data. Module 9 explains how the ₹1,000 crore allocation was decided. `Formulas_and_Glossary.html` collects every term and formula.
- **Packaging.** `__pycache__` folders removed and `MANIFEST_SHA256.txt` regenerated.

---

# NovaFin final code submission — GroupX placeholder

## Official assignment and submission rules
- Authoritative requirement: `data/NovaFin_Group_Capstone_Project_CORRECTED.docx`; 9 official modules.
- **GroupX is a placeholder**. Rename the ZIP/PDF/PPT with the actual group number before submitting.
- Report and PPT are **not inside** this ZIP. Upload them separately.
- All monetary dataset variables are synthetic INR lakh unless a column's context indicates a quote price or another unit. Board capital is INR crore (1 crore = 100 lakh).
- Final planning: **HFT INR 10 crore** (1 research, 2 conditional pilot, 7 scaling reserve); liquidity INR 260 crore. **Zero live HFT authorized so far** is a different measure from the INR 10 crore envelope. The original 0-HFT scenario is historical only. No live trading or lending authority is implied.

## Folder architecture
- Nine `Module_XX_Name` folders: source datasets, original analysis notebooks, reviewed model outputs, and latest result extracts, plus `Final_Study_Guide.html`.
- `src/`: original full-project source pipeline, remains executable and unchanged for reproducibility.
- `tests/`: original model/finance regression tests.
- `Research_Extensions/Calculated_Risk_Modules_1_4_8`: standalone M1–4/M8 calculated-risk model challengers and tests.
- `Research_Extensions/Market_Forecasting_and_Portfolio`: standalone M5/M6 horizon, regime, GARCH, shrinkage and turnover-aware pipeline and tests.
- `Research_Extensions/HFT_Advanced`: standalone M7 HFT advanced pipeline and tests.
- `Proposed_Staged_Board_Allocation_INR_crore.csv`: final planning envelope and conditional release stages.
- `Supplementary_Liquidity/` is optional research data; it is not an official tenth module.

## Reproduce core analysis
```
python -m pip install -r requirements.txt
python src/run_analysis.py --modules all
python -m unittest discover -s tests -v
```

## Reproduce each research extension
```
cd Research_Extensions/Calculated_Risk_Modules_1_4_8
python -m pip install -r requirements.txt
python src/review.py
python src/additional_diagnostics.py
python -m unittest discover -s tests -v

cd ../Market_Forecasting_and_Portfolio
python -m pip install -r requirements.txt
python turnover_risk_upgrade.py --output rerun
python -m unittest test_upgrade -v

cd ../HFT_Advanced
python -m pip install -r requirements.txt
python hft_upgrade.py
python pilot_controls.py
python -m unittest discover -s tests -v
```

The documented original and enhanced results use the previously examined synthetic datasets. Models selected for classroom comparison are **not** independently prospectively validated. Model gates remain unpassed for M1 and M5, churn ranking is unreliable, and HFT lacks event-sequencing/fills. Policy caps and HFT research budgets are illustrative and contingent on validation.

## Do not confuse current and baseline allocation
Core `python src/run_analysis.py --modules 11` NOW reads the final `Proposed_Staged_Board_Allocation_INR_crore.csv`; it regenerates `outputs/m11_board_allocation.csv` and `outputs/results.json` with INR 10 crore HFT and INR 260 crore liquidity. The historical HFT=0 case is saved solely as `outputs/historical_m11_board_allocation_pre_enhancement.csv`. Do not report that historical case as the current Board recommendation.

ADDITIONAL FINANCE NPV EVIDENCE: Module_03_Fraud_Detection/Latest_Research_Results/fraud_npv_scenarios.csv and Module_09_Integrated_Capital_Allocation/financial_value_npv_scenarios.py, fraud_npv_scenarios.csv, credit_unit_npv_examples.csv, retention_unit_npv_examples.csv, financial_npv_assumptions.md. NPV cashflow timing, event volume, discount rate, implementation cost and incrementality are illustrative and clearly documented. Three new financial NPV regression tests pass.
