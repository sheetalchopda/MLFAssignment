"""NovaFin reviewed capstone orchestrator.

Run ``python src/run_analysis.py --modules all`` from the extracted project.
Implementation is split into classification_modules.py, market_modules.py,
risk_modules.py and ml_utils.py. The complete package is required.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DATA, OUT, CHART, MODELS = (ROOT / n for n in ('data', 'outputs', 'charts', 'models'))
results = {}


def configure(root=None, reset=True):
    """Explicit initialization; importing this module does not write files."""
    global ROOT, DATA, OUT, CHART, MODELS
    if root is not None:
        ROOT = Path(root).resolve()
    DATA, OUT, CHART, MODELS = (ROOT / n for n in ('data', 'outputs', 'charts', 'models'))
    for directory in (OUT, CHART, MODELS):
        directory.mkdir(parents=True, exist_ok=True)
    if reset or not results:
        results.clear()
        results.update({'metadata': {
            'project_version': '2.0-reviewed', 'seed': SEED,
            'data_kind': 'supplied synthetic teaching data',
            'evaluation': 'Retrospective holdout re-evaluation after code review; original holdouts were previously inspected. No fresh prospective test is claimed.',
            'data_units': 'Corrected brief: synthetic monetary fields in INR lakh unless quote/column context overrides; Board budget in INR crore.',
            'python': platform.python_version(),
            'packages': {n: importlib.metadata.version(n) for n in ['numpy','pandas','scipy','scikit-learn','matplotlib','joblib']},
            'metric_convention': 'average_precision and legacy pr_auc both mean sklearn average precision, not trapezoidal PR area.',
            'decision_convention': 'Historical educational scorecards; all release recommendations remain conditional on prospective validation.'
        }, 'modules': {}, 'data_quality': {}})
    return ROOT


def obj(value):
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (np.floating,)): return float(value)
    if isinstance(value, (np.bool_,)): return bool(value)
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, (pd.Timestamp, Path)): return str(value)
    raise TypeError(f'Cannot serialize {type(value)}')


def save():
    OUT.mkdir(parents=True, exist_ok=True)
    temp = OUT / 'results.tmp'
    temp.write_text(json.dumps(results, indent=2, default=obj, allow_nan=False), encoding='utf-8')
    temp.replace(OUT / 'results.json')


def audit(frame, name):
    numeric = frame.select_dtypes(include='number')
    results.setdefault('data_quality', {})[name] = {
        'rows': len(frame), 'columns': len(frame.columns),
        'missing_cells': int(frame.isna().sum().sum()),
        'duplicate_rows': int(frame.duplicated().sum()),
        'infinite_numeric_cells': int(np.isinf(numeric.to_numpy()).sum()),
    }
    if np.isinf(numeric.to_numpy()).any():
        raise ValueError(f'{name}: infinite source values require remediation')


def preprocessor(X, scale=True):
    cats = X.select_dtypes(include=['object', 'category', 'string']).columns.tolist()
    nums = [c for c in X if c not in cats]
    numeric = Pipeline([('impute', SimpleImputer(strategy='median')),
                        ('scale', StandardScaler() if scale else 'passthrough')])
    categorical = Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                            ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])
    return ColumnTransformer([('num', numeric, nums), ('cat', categorical, cats)], sparse_threshold=0)


def plot_bar(x, y, title, file, rot=0):
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.bar([str(v) for v in x], y, color='#187c8c')
    ax.set_title(title.replace('₹', 'INR'), fontsize=12)
    ax.tick_params(axis='x', labelrotation=rot, labelsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(CHART / file, dpi=150)
    plt.close(fig)


def _context():
    if not results: configure()
    return sys.modules[__name__]


def module1():
    from classification_modules import module1 as run
    return run(_context())


def module2():
    from classification_modules import module2 as run
    return run(_context())


def module3():
    from classification_modules import module3 as run
    return run(_context())


def module4():
    from classification_modules import module4 as run
    return run(_context())


def module5_6():
    from market_modules import module5_6 as run
    return run(_context())


def module7():
    from market_modules import module7 as run
    return run(_context())


def module9():
    from risk_modules import module9 as run
    return run(_context())


def module10():
    from risk_modules import module10 as run
    return run(_context())


def module11():
    """Build the current approved-for-planning (NOT approved-for-trading) budget.

    The final scenario is stored in the canonical board ledger, not in an old
    hardcoded baseline. It is deliberately separate from permission to trade:
    HFT receives an INR 10 crore *planning envelope*, while automatically
    authorized live HFT remains INR 0 pending independently checked evidence.
    """
    required = {'1','2','3','4','5','6','7','9','10'}
    missing = required - set(results['modules'])
    if missing:
        raise ValueError(f'Run prerequisite modules before allocation: {sorted(missing)}')
    ledger = ROOT / 'Proposed_Staged_Board_Allocation_INR_crore.csv'
    if not ledger.exists():
        raise FileNotFoundError(f'Missing current board capital ledger: {ledger}')
    frame = pd.read_csv(ledger)
    columns = ['Capital_bucket','INR_crore','Release_Status','Rationale',
               'Original_INR_crore','Change_INR_crore',
               'Automatic_live_risk_release_INR_crore',
               'Conditional_initial_stage_cap_INR_crore',
               'Remaining_reserved_INR_crore','Stage_release_conditions']
    absent = set(columns) - set(frame.columns)
    if absent:
        raise ValueError(f'Capital ledger lacks {sorted(absent)}')
    nums = ['INR_crore','Original_INR_crore','Change_INR_crore',
            'Automatic_live_risk_release_INR_crore',
            'Conditional_initial_stage_cap_INR_crore',
            'Remaining_reserved_INR_crore']
    for col in nums:
        frame[col] = pd.to_numeric(frame[col], errors='raise')
    if len(frame) != 8 or frame.Capital_bucket.duplicated().any():
        raise ValueError('Expected 8 distinct planning envelopes')
    if any(frame[c].isna().any() for c in columns):
        raise ValueError('Capital ledger cannot contain blank policy fields')
    if (frame[['INR_crore','Conditional_initial_stage_cap_INR_crore','Remaining_reserved_INR_crore','Automatic_live_risk_release_INR_crore']] < 0).any().any():
        raise ValueError('Negative current/staged capital allocation')
    if not np.isclose(frame.INR_crore.sum(), 1000):
        raise ValueError('Planning envelope must total INR 1000 crore')
    if not np.allclose(frame.INR_crore,frame.Conditional_initial_stage_cap_INR_crore + frame.Remaining_reserved_INR_crore,atol=1e-8):
        raise ValueError('Stage caps plus reserved capital must match each envelope')
    if not np.allclose(frame.INR_crore,frame.Original_INR_crore+frame.Change_INR_crore,atol=1e-8):
        raise ValueError('Changes must reconcile to original budgets')
    hft = frame.set_index('Capital_bucket').loc['HFT research and conditional trading']
    liquid = frame.set_index('Capital_bucket').loc['Liquidity reserve']
    if not (np.isclose(hft.INR_crore,10) and np.isclose(liquid.INR_crore,260)
            and np.isclose(hft.Conditional_initial_stage_cap_INR_crore,3)
            and np.isclose(hft.Remaining_reserved_INR_crore,7)):
        raise ValueError('Expected the documented HFT 10/3/7 and liquidity 260 scenario')
    if not np.isclose(frame.Automatic_live_risk_release_INR_crore.sum(),0):
        raise ValueError('No trading-risk capital is automatically authorized')
    frame[columns].to_csv(OUT / 'm11_board_allocation.csv', index=False)
    allocation = [dict(bucket=r.Capital_bucket,inr_crore=float(r.INR_crore),
                       status=r.Release_Status,reason=r.Rationale,
                       original_crore=float(r.Original_INR_crore),
                       change_crore=float(r.Change_INR_crore),
                       conditional_initial_stage_cap_crore=float(r.Conditional_initial_stage_cap_INR_crore),
                       reserved_crore=float(r.Remaining_reserved_INR_crore),
                       automatic_live_risk_release_crore=float(r.Automatic_live_risk_release_INR_crore),
                       release_conditions=r.Stage_release_conditions)
                  for r in frame.itertuples(index=False)]
    results['modules']['11'] = {
        'title':'Integrated conditional capital allocation - final proposed scenario',
        'allocation':allocation,
        'total_crore':1000,
        'automatic_risk_release_crore':0,
        'hft_planning_envelope_crore':10,
        'hft_research_and_data_crore':1,
        'hft_conditional_live_pilot_crore':2,
        'hft_future_scaling_reserve_crore':7,
        'hft_live_trading_approved':False,
        'liquidity_reserve_crore':260,
        'conditional_stage_caps_crore':float(frame.Conditional_initial_stage_cap_INR_crore.sum()),
        'remaining_reserved_crore':float(frame.Remaining_reserved_INR_crore.sum()),
        'explicit_equity_hold_crore':90,
        'historical_hft_envelope_crore':0,
        'historical_liquidity_envelope_crore':270,
        'decision_rule':'INR 10 crore earmarked for HFT research/conditional pilot/scaling reserve, sourced from a proposed 270-to-260 liquidity transfer. Live trading is not authorized without fill and data evidence.',
        'interim_cash_rule':'Unreleased amounts remain inside the single INR 1000 crore budget; do not double count.',
        'evidence_links':{k:f'outputs/results.json/modules/{k}' for k in sorted(required)},
        'gates':frame.Stage_release_conditions.tolist(),
        'assumptions':['Budget amounts are managerial research scenarios, not statistical outputs or regulatory capital.',
                       'Source monetary units are synthetic INR lakh except quote-context amounts; board units are INR crore.',
                       'Transfer from liquidity requires a verified funding floor and Treasury signoff.',
                       'HFT event timestamps and missing fills do not support executable profit estimates.',
                       'No capital is automatically released for trading by this model.'],
    }
    save()


def plot_overview():
    allocation = results['modules']['11']['allocation']
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    ax.barh([a['bucket'] for a in allocation][::-1], [a['inr_crore'] for a in allocation][::-1], color='#187c8c')
    ax.set_xlabel('INR crore budget envelope')
    ax.set_title('Conditional Board envelope totals INR 1000 crore')
    ax.spines[['top','right']].set_visible(False)
    fig.tight_layout(); fig.savefig(CHART/'m11_capital.png', dpi=150); plt.close(fig)


def source_manifest():
    sources = []
    for f in sorted(DATA.iterdir()):
        if f.is_file():
            sources.append({'file':f.name,'bytes':f.stat().st_size,'sha256':hashlib.sha256(f.read_bytes()).hexdigest()})
    (OUT/'source_manifest.json').write_text(json.dumps(sources,indent=2),encoding='utf-8')
    results['metadata']['source_fingerprints']={row['file']:row['sha256'] for row in sources}
    code_names=['run_analysis.py','classification_modules.py','ml_utils.py','market_modules.py','risk_modules.py']
    results['metadata']['analysis_code_fingerprints']={name:hashlib.sha256((ROOT/'src'/name).read_bytes()).hexdigest() for name in code_names}
    customer_ids=set(pd.read_csv(DATA/'nova_customers.csv',usecols=['Customer_ID']).Customer_ID)
    loan_ids=set(pd.read_csv(DATA/'nova_loans.csv',usecols=['Customer_ID']).Customer_ID)
    transaction_ids=set(pd.read_csv(DATA/'nova_transactions.csv',usecols=['Customer_ID']).Customer_ID)
    results['metadata']['identity_join_checks']={
        'customer_analytics_ids_overlapping_loan_ids':len(customer_ids & loan_ids),
        'customer_analytics_ids_overlapping_transaction_customer_ids':len(customer_ids & transaction_ids),
        'loan_ids_overlapping_transaction_customer_ids':len(loan_ids & transaction_ids),
        'interpretation':'The customer analytics file cannot be joined to lending/transactions on supplied Customer_ID. Integration is at policy level.'}
    return sources


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--modules', default='all', help='Comma-separated 1,2,3,4,5-6,7,9,10,11 or all')
    args = parser.parse_args(argv)
    configure(args.root)
    if not DATA.is_dir(): raise FileNotFoundError(f'Data directory missing: {DATA}')
    source_manifest()
    jobs = {'1':module1,'2':module2,'3':module3,'4':module4,'5-6':module5_6,'7':module7,'9':module9,'10':module10,'11':module11}
    chosen = list(jobs) if args.modules=='all' else args.modules.split(',')
    if any(k not in jobs for k in chosen): parser.error('Unknown module; use --help')
    if args.modules != 'all' and (OUT/'results.json').exists():
        previous = json.loads((OUT/'results.json').read_text(encoding='utf-8'))
        if previous.get('metadata',{}).get('project_version') == '2.0-reviewed':
            for key in ('source_fingerprints','analysis_code_fingerprints'):
                if previous['metadata'].get(key) != results['metadata'].get(key):
                    raise ValueError('Partial rerun would mix changed inputs or analysis code with older results. Run --modules all.')
            results['modules'].update(previous['modules'])
            results['data_quality'].update(previous.get('data_quality',{}))
    for name in chosen:
        start = time.perf_counter(); print(f'START {name}',flush=True)
        jobs[name]()
        print(f'DONE {name} in {time.perf_counter()-start:.1f}s',flush=True)
    # Never retain an allocation narrative from an earlier prerequisite run.
    if '11' not in chosen and {'1','2','3','4','5','6','7','9','10'}.issubset(results['modules']):
        module11()
    if '11' in results['modules']: plot_overview()
    save(); print(f'COMPLETE {OUT / "results.json"}',flush=True)


if __name__ == '__main__':
    main()
