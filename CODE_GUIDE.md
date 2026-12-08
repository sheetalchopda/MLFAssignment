# NovaFin Capstone — Code and Reproducibility Guide (v2, 2 December 2026)

This guide explains how to run, read and reuse the NovaFin code. It matches Section 13 of `Group9_Report.pdf`.
All data are synthetic and for educational use. The random seed is 42 everywhere. No paid APIs are used.

## 1. What is in the package

| Path | Contents |
|---|---|
| `data/` | The eight source datasets and the corrected brief (`NovaFin_Group_Capstone_Project_CORRECTED.docx`) |
| `src/run_analysis.py` | Command-line orchestrator: `--modules 1,2,3,4,5-6,7,9,10,11` or `all` |
| `src/ml_utils.py` | Reusable helpers: splits, metrics, cost-optimal threshold, scenario NPV, ECL, exact linear SHAP |
| `src/classification_modules.py` | Modules 1–4 (corporate finance, credit, fraud, customer) |
| `src/market_modules.py` | Modules 5–6 (equity, portfolio) and the supplementary liquidity analysis |
| `src/risk_modules.py` | Module 7 HFT and Module 8 derivatives (Black-Scholes, Greeks, hedging) |
| `tools/allocation_evidence.py` | Module 9 evidence table and first-stage expected/stress loss (new in v2) |
| `tools/signal_audit.py` | Module 5 signal audit: data diagnostics, 6 algorithms × 2 feature sets, robustness and placebo checks on train + validation only (new in v2) |
| `tools/report_assets.py` | Rebuilds every v2 report figure and table into `report_assets/` (new in v2) |
| `tools/build_report_v2.py`, `tools/build_deck_v2.py` | Rebuild the v2 report (DOCX) and Board deck (PPTX) from `report_assets/` (new in v2) |
| `tools/build_report_tex.py` | LaTeX edition of the report: runs the same content as `build_report_v2.py` with LaTeX output; compile with XeLaTeX |
| `tests/` | 51 unit tests: finance identities, leakage guards, metric definitions, allocation ledger |
| `Module_0X_<Name>/` | Executed notebook, module dataset, generated outputs, study guide |
| `Research_Extensions/` | Three standalone challenger pipelines, each with its own README, requirements and tests |
| `outputs/`, `charts/`, `models/` | Generated results (`outputs/results.json` is authoritative), figures and fitted models |
| `report_assets/` | Figures, tables and `facts.json` behind every number in the v2 report and deck |

## 2. Module numbering

The official brief numbers modules 1–9. The runner keeps the original analysis IDs, which also prefix the output files.

| Official module | Runner ID | Implementation |
|---|---|---|
| 1 Corporate finance | `1` | `classification_modules.py::module1` |
| 2 Credit risk | `2` | `classification_modules.py::module2` |
| 3 Fraud detection | `3` | `classification_modules.py::module3` |
| 4 Customer analytics | `4` | `classification_modules.py::module4` |
| 5 Equity markets, 6 Portfolio | `5-6` (one stage) | `market_modules.py::module5_6` |
| 7 HFT | `9` | `risk_modules.py::module9` and `Research_Extensions/HFT_Advanced` |
| 8 Derivatives | `10` | `risk_modules.py::module10` |
| 9 Capital allocation | `11` | `run_analysis.py::module11` and `tools/allocation_evidence.py` |
| Liquidity (supplementary, not an official module) | `7` | `market_modules.py::module7` |

## 3. Run it locally

```
python -m pip install -r requirements.txt
python src/run_analysis.py --modules all        # about 1 minute; writes outputs/, charts/, models/
python tools/allocation_evidence.py             # Module 9 evidence table
python tools/signal_audit.py                    # Module 5 signal audit (~10 minutes)
python -m unittest discover -s tests -v         # 51 tests
```

Run a single module with, for example, `python src/run_analysis.py --modules 2`. Partial reruns refuse to mix changed data or code with older results; if that happens, run `--modules all`. Module 9 (`11`) needs every earlier module, so run `all` first.

To rebuild the v2 report figures and documents (optional):

```
python -m pip install -r tools/requirements-docs.txt
python tools/report_assets.py                  # needs outputs/m5_signal_audit.json and m9_allocation_evidence.json
python tools/build_report_v2.py . Group9_Report.docx
python tools/build_deck_v2.py  . Group9_PPT.pptx
python tools/build_report_tex.py . latex          # LaTeX edition: latex/Group9_Report.tex + charts/ + fonts/
```

Compile the LaTeX edition with XeLaTeX (`cd latex && latexmk -xelatex Group9_Report.tex`), or upload the folder to Overleaf and set Menu → Compiler → XeLaTeX. The DejaVu fonts it uses are bundled in `latex/fonts/`, so no system fonts are needed.

## 4. Run the research extensions

Each extension runs from its own folder:

```
cd Research_Extensions/Calculated_Risk_Modules_1_4_8
python src/review.py && python src/additional_diagnostics.py && python -m unittest discover -s tests -v

cd ../Market_Forecasting_and_Portfolio
python turnover_risk_upgrade.py --output rerun && python -m unittest test_upgrade -v

cd ../HFT_Advanced
python hft_upgrade.py && python pilot_controls.py && python -m unittest discover -s tests -v
```

## 5. Run it in Google Colab

```
from google.colab import files; files.upload()        # upload GroupX_Code_v2.zip
!unzip -q GroupX_Code_v2.zip && %cd GroupX_Code
!pip -q install -r requirements.txt
!python src/run_analysis.py --modules all
```

Then open any `Module_0X_<Name>/Module_0X_Analysis.ipynb`. Each module notebook displays the verified results, tables and charts. Set `RERUN = True` in its first code cell to retrain that module from source. `NovaFin_Complete_Analysis.ipynb` retrains everything end to end and runs the unit tests.

## 6. Reusable building blocks

Every module follows one pattern: split, compare models against a baseline, select on validation, convert the prediction into a financial metric, stress it, then decide. The helpers make that pattern reusable for a new business line:

```python
import sys; sys.path.insert(0, "src")
from ml_utils import (stratified_split, whole_date_split, binary_metrics, optimal_cost_threshold,
                      operational_cost, scenario_npv, ecl_values, linear_logodds_shap)

tr, va, te = stratified_split(y, seed=42)                    # 60/20/20, class-stratified
tr, va, te = whole_date_split(df.Timestamp)                  # chronological, whole dates
m = binary_metrics(y_te, p_te, threshold=0.5)                # AUC, AP, Brier, precision, recall, F1
th, curve = optimal_cost_threshold(y_va, p_va, miss_cost=10_000, false_cost=500)
lgd, ecl = ecl_values(pd_hat, loan_amount, collateral, recovery=0.7)     # ECL = PD x LGD x EAD
base, fail, exp_npv = scenario_npv(I, revenues, cost, discount, p_success)   # expected NPV
phi, base_value, names, err = linear_logodds_shap(pipeline, X_tr, X_eval)   # exact linear SHAP
```

## 7. Validation rules the code enforces

- Models, thresholds and policies are chosen on validation data. Test data are used only for reporting.
- Splits follow time wherever time exists: transactions use whole-date splits; equities use purged walk-forward refits with a one-session execution delay; HFT uses whole trading days.
- A simple baseline always competes: the training prior, a zero or mean return, a median liquidity forecast, or Black-Scholes. When the baseline wins, it is kept.
- Leaky fields are excluded from features. These are revenue projections and `Expected_ROI` (M1), the offered `Interest_Rate` (M2), `Future_Return_100ms` and `Future_Price_100ms` (M7), and market prices (M8).
- Decision thresholds come from economics (fraud cost, credit risk appetite, HFT cost hurdle), never from a default 0.5.

## 8. Reproducibility record (checked 2 December 2026)

- Reference environment is `requirements.txt`: numpy 2.3.5, pandas 2.2.3, scipy 1.17.0, scikit-learn 1.8.0, matplotlib 3.10.8 and joblib 1.5.3. It was checked on Python 3.13.5.
- `--modules all` in that environment reproduced 1,385 of 1,389 numeric results in `outputs/results.json` exactly. The other 4 are random-forest residual option-pricing errors that differ in the fourth decimal (for example, validation MAE 6.1679 vs 6.1681). They do not change any model selection. The shipped `outputs/` are the original submitted results.
- Unit tests pass: 51/51 core, 9/9 calculated-risk, 12/12 market and 9/9 HFT. All nine module notebooks and `NovaFin_Complete_Analysis.ipynb` execute without errors.
- The market extension reran end to end and reproduced `portfolio_comparison.csv` to within 1e-6.
- The Module 5 signal audit (`tools/signal_audit.py`, about 10 minutes) was run in the pinned environment and produced the shipped `outputs/m5_signal_audit.json`. With scikit-learn 1.6.1 only the random-forest rows differ (third decimal of IC), and no conclusion changes.

## 9. Troubleshooting

- **Windows path length.** Some research-extension paths are deep. Extract the ZIP to a short folder such as `C:\NovaFin`, or enable Windows long-path support.
- **"Could not find the number of physical cores" warning on Windows 11.** This is a harmless joblib message about the removed `wmic` tool.
- **"Partial rerun would mix changed inputs".** Run `python src/run_analysis.py --modules all`.
