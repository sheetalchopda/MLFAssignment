"""Build the portable learning notebook using only the Python standard library."""
import json
from pathlib import Path
import textwrap

ROOT=Path(__file__).resolve().parents[1]
cells=[]
def md(s): cells.append({'cell_type':'markdown','metadata':{},'source':textwrap.dedent(s).strip().splitlines(True)})
def code(s): cells.append({'cell_type':'code','metadata':{},'source':textwrap.dedent(s).strip().splitlines(True),'execution_count':None,'outputs':[]})
md('''
# NovaFin reviewed capstone version 2

This notebook runs the complete reviewed project and explains each decision. It needs the **complete project ZIP**, including `data/` and all of `src/`. The Python script is an entry point to several modules, so uploading that script alone is insufficient.

**Interpretation:** these synthetic datasets and holdouts were inspected in the earlier project. Results are a retrospective re-evaluation after code corrections, not a new blind or prospective bank trial. Only the brief's fraud costs and Board allocation are explicitly in INR; other monetary fields have unknown scale or horizon.
''')
md('''
## 1 Locate or extract the project

In Colab, upload `NovaFin_Capstone_Complete.zip` into the Files panel, or upload the extracted folder. Locally, open this notebook from the extracted project. This cell discovers either arrangement and rejects archive paths outside the extraction folder.
''')
code('''
from pathlib import Path
import json, os, sys, zipfile

cwd=Path.cwd()
candidates=[cwd, cwd/'NovaFin_Capstone_Project', Path('/content/NovaFin_Capstone_Project')]
PROJECT=next((p for p in candidates if (p/'src/run_analysis.py').exists()), None)
if PROJECT is None:
    archives=list(cwd.glob('NovaFin_Capstone_Complete*.zip'))
    if not archives and Path('/content').exists():
        archives=list(Path('/content').glob('NovaFin_Capstone_Complete*.zip'))
    if archives:
        destination=archives[0].parent.resolve()
        with zipfile.ZipFile(archives[0]) as archive:
            for name in archive.namelist():
                resolved=(destination/name).resolve()
                if destination not in resolved.parents:
                    raise ValueError('Unsafe ZIP member path')
            archive.extractall(destination)
        PROJECT=destination/'NovaFin_Capstone_Project'
if PROJECT is None or not (PROJECT/'data').is_dir():
    raise FileNotFoundError('Upload/extract the complete project ZIP, including its data folder.')
PROJECT=PROJECT.resolve()
os.chdir(PROJECT)
if str(PROJECT/'src') not in sys.path:
    sys.path.insert(0,str(PROJECT/'src'))
print('Project:', PROJECT)
''')
md('''
## 2 Install dependencies if needed

Tested on Python 3.12.14. In a fresh notebook, uncomment the following code to install the exact tested package versions. Restart the kernel/runtime after installation if it asks. No API key or paid ML service is used by the finance models.
''')
code('''
# import subprocess
# subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-r', str(PROJECT/'requirements.txt')])
import numpy as np
import pandas as pd
from IPython.display import display, Image
print('Python:', sys.version.split()[0])
''')
md('''
## 3 Execute the reviewed analysis

The pipeline writes source fingerprints, fitted models, calibration tables, sensitivity outputs, score provenance, and `outputs/results.json`. It can be run without a network connection once dependencies are installed. Models and thresholds are selected using validation data, with final evaluation records kept separate.
''')
code('''
import run_analysis as analysis
analysis.main(['--root',str(PROJECT),'--modules','all'])
R=json.loads((PROJECT/'outputs/results.json').read_text())
M=R['modules']
print('Completed modules:', ', '.join(M))
''')
code('''
display(pd.DataFrame(R['data_quality']).T)
print(R['metadata']['evaluation'])
print('Identity join audit:', R['metadata']['identity_join_checks'])
''')
md('''
## Module 1 Strategic finance

A prior baseline competes with the classifiers. Financial scenarios discount each year's cash flow and pay failure salvage only at the end of year 3. A favorable success score does not automatically authorize funding. The output separates base, adverse and optimistic scenario values. Classifier fit, validation and evaluation evidence are distinct.

Read `classification_modules.module1` and `ml_utils.scenario_npv`. Question to explain: why does a weak classifier require a human gate even if a proposal has attractive assumptions?
''')
code('''
print('Selected model:', M['1']['selected_model'])
display(pd.DataFrame(M['1']['validation']).T)
print('Decisions:', M['1']['by_decision'])
display(pd.read_csv(PROJECT/'outputs/m1_initiative_decisions.csv').head(8))
''')
md('''
## Module 2 Credit risk and expected loss

The primary model excludes offered interest rate because the file does not establish whether it is known before underwriting. Validation Brier loss selects a probability model, while ROC-AUC and average precision evaluate ranking. A label horizon is not supplied, so do not call this a proven 12-month PD model.

ECL is a scenario: probability of the supplied default label × assumed loss given default × original loan amount. Calibration and collateral recovery assumptions affect the amounts. The SHAP export explains the **actual selected model**, with output scale and additivity error reported.
''')
code('''
print('Selected:', M['2']['selected_model'])
print('Evaluation:', M['2']['test'])
print('SHAP:', M['2']['explainability']['method'])
display(pd.read_csv(PROJECT/'outputs/m2_ecl_sensitivity.csv'))
display(pd.read_csv(PROJECT/'outputs/m2_shap_importance.csv').head(8))
''')
md('''
## Module 3 Fraud investigation

The earlier training period is separated into model-fit and later calibration periods. Whole validation dates select both the algorithm and the threshold by INR 10,000 per miss plus INR 500 per false alarm. Exact cutoffs include flag-none and flag-all. The later evaluation period is not used to select the threshold. Isolation Forest is evaluated at a validation-matched investigation budget.

Average precision measures ranking under imbalance. Cost determines the operating decision; the two objectives need not pick the same model.
''')
code('''
print('Selected:', M['3']['selected_model'])
print('Threshold:', M['3']['threshold_selected_on_validation'])
print('Test cost:', M['3']['holdout_cost_inr'])
print('Never-flag cost:', M['3']['never_flag_cost_inr'])
print('Confusion:', M['3']['test_at_selected_threshold']['confusion'])
display(Image(filename=str(PROJECT/'charts/m3_cost.png')))
''')
md('''
## Module 4 Churn and customer value

The supplied Estimated_CLV target is a synthetic benchmark, not realized future revenue. A high CLV regression R-squared does not validate churn prediction or campaign uplift. The validation gate decides whether churn can influence ranking. If it fails, the recommended 1,000-contact demonstration uses CLV only.

This is an assumed pre-outcome historical cohort. There is no current active-customer status or approved contact list; the code sends nothing. Actual churn labels are not used to select eligible customers or rank contacts.
''')
code('''
print('Method:', M['4']['targeting_method'])
print('Churn metrics:', M['4']['churn_test'])
print('CLV R-squared:', M['4']['clv_test_r2'])
contacts=pd.read_csv(PROJECT/'outputs/m4_customer_retention_rank.csv')
assert int(contacts.Contact_Top_1000.sum())==1000
display(contacts.head(10))
''')
md('''
## Modules 5 and 6 Equity forecasts and portfolios

Recomputed past-close features exclude inconsistent OHLC and shared macro fields. A signal at close t is executed at close t+1, then held to close t+6. Six-session purges prevent label windows crossing the development/evaluation boundaries.

The forecast champion can be a constant baseline. The selected ML challenger is still used to complete the ranking and portfolio exercises, clearly labelled as a challenger. Actual holdings drift between five-session rebalances. Fees apply to traded notional, initial purchase and final liquidation. Each benchmark uses the same accounting.
''')
code('''
print('Forecast champion:', M['5']['selected_model'])
print('ML challenger:', M['5']['selected_ml_model'])
display(pd.DataFrame(M['5']['test_by_model']).T)
display(pd.DataFrame(M['6']['strategies']).T)
display(Image(filename=str(PROJECT/'charts/m6_portfolios.png')))
''')
code('''
print('Market data consistency:', M['5']['quality'])
display(pd.read_csv(PROJECT/'outputs/m6_all_weights.csv').head(15))
display(pd.read_csv(PROJECT/'outputs/m6_cost_sensitivity.csv').head(12))
''')
md('''
## Supplementary Module 7 Liquidity

A forecast must beat sensible constant baselines as well as yesterday's gap. A training median can be better than a complex ML model. The next-day target is purged at development boundaries. Stress results do not establish a regulatory liquidity coverage ratio; source units and horizons remain unspecified.
''')
code('''
print('Selected:', M['7']['selected_model'])
display(pd.DataFrame(M['7']['validation']).T)
print('Test MAE:', M['7']['test_mae'])
print('Persistence MAE:', M['7']['test_naive_last_gap_mae'])
display(pd.read_csv(PROJECT/'outputs/m7_liquidity_holdout.csv').head())
''')
md('''
## Module 9 HFT event diagnostics

Both classifiers use the same explicitly listed, contemporaneous features. Separate whole trading days form train/validation/evaluation periods. Threshold selection includes abstaining. A positive 100 ms event proxy does not prove an executable strategy: recorded timestamps have minute precision and no queue position or fills are supplied. Do not compound or annualize these event proxies. Live allocation remains zero.
''')
code('''
print('Selected:', M['9']['selected_model'])
print('Macro F1:', M['9']['test_macro_f1'])
print('Threshold:', M['9']['selected_threshold_on_validation'])
print('Proxy diagnostics:', M['9']['test_signal_stats'])
print('Decision:', M['9']['recommendation'])
''')
md('''
## Module 10 Option pricing and hedging

Compare a recomputed European no-dividend Black-Scholes model with bounded residual corrections. The selected method may remain Black-Scholes. Invalid inputs are rejected; expiry and zero volatility have explicit limit treatment. Greeks are from the analytical benchmark, not derivatives of a residual ML model.

A long put has negative delta and needs positive underlying exposure for delta neutralization. Vega per a one-percentage-point volatility change is one hundredth of vega per absolute volatility unit. Flagged price-bound violations may be synthetic-data or contract-specification issues, not proof of tradable arbitrage.
''')
code('''
print('Selected:', M['10']['selected_model'])
display(pd.DataFrame(M['10']['validation']).T)
print('Test:', M['10']['test'])
print('Hedge:', M['10']['hedge_example'])
display(pd.read_csv(PROJECT/'outputs/m10_option_prices_greeks.csv').head())
''')
md('''
## Module 11 Board allocation

The budget is a managerial envelope, not an identified optimum or the sum of incomparable dataset currency values. Separate an allocated budget from authority to deploy it. Held amounts remain in cash/liquid reserves inside the same INR 1,000 crore total; never count them twice.
''')
code('''
allocation=pd.read_csv(PROJECT/'outputs/m11_board_allocation.csv')
assert allocation.INR_crore.sum()==1000
assert M['11']['automatic_risk_release_crore']==0
display(allocation)
print(M['11']['interim_cash_rule'])
''')
md('''
## Verify calculations and rebuild the documents

The regression tests address actual bugs and financial boundaries rather than requiring a particular winning model or return. They include hand costs, exact threshold search, own-row exclusion from cross-fitting, self-financing portfolio trades, delayed targets, option parity and numerical Greek checks.
''')
code('''
import subprocess
subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-v'],cwd=PROJECT,check=True)
# Optional document regeneration after analysis:
# subprocess.run([sys.executable,'src/make_documents.py'],cwd=PROJECT,check=True)
''')
md('''
## Presentation checklist

Be able to explain the target horizon, information available at decision time, comparison baseline, chosen validation metric, financial cost formula, uncertainty and release gate for your module. Distinguish an algorithm that fits synthetic labels from a decision that has demonstrated business value.

Detailed material: `docs/module_guides/`, `docs/Presentation_and_Viva_Playbook.docx`, `docs/Reproducibility_and_Code_Guide.docx`, and `REVISION_NOTES.md`.
''')
notebook={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.12.14'}},'nbformat':4,'nbformat_minor':4}
for cell in cells:
 if cell['cell_type']=='code': compile(''.join(cell['source']),'<notebook>','exec')
(ROOT/'NovaFin_Colab_Notebook.ipynb').write_text(json.dumps(notebook,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
print('Wrote notebook:',len(cells),'cells,',sum(c['cell_type']=='code' for c in cells),'executable code cells')
