"""Build reviewed teaching documents from the current evidence ledger.

Run from the project root: python src/make_documents.py.
No model metrics or winning model names are duplicated in this generator.
"""
from __future__ import annotations
import json
import re
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs'
GUIDES = DOCS / 'module_guides'
ORDER = (1, 2, 3, 4, 5, 6, 7, 9, 10, 11)
INFO = {
    1: ('Corporate finance', 'strategic_initiatives.csv', 'classification_modules.py', 'module1', 'm1_initiative_decisions.csv'),
    2: ('Credit risk', 'nova_loans.csv', 'classification_modules.py', 'module2', 'm2_loan_decisions.csv'),
    3: ('Fraud detection', 'nova_transactions.csv', 'classification_modules.py', 'module3', 'm3_holdout_fraud_queue.csv'),
    4: ('Customer analytics', 'nova_customers.csv', 'classification_modules.py', 'module4', 'm4_customer_retention_rank.csv'),
    5: ('Equity forecasting', 'nova_market_data.csv', 'market_modules.py', 'module5_6', 'm5_market_predictions.csv'),
    6: ('Portfolio construction', 'nova_market_data.csv', 'market_modules.py', 'module5_6', 'm6_all_weights.csv'),
    7: ('Liquidity and treasury', 'nova_liquidity.csv', 'market_modules.py', 'module7', 'm7_liquidity_holdout.csv'),
    9: ('HFT research', 'nova_hft_orderbook.zip', 'risk_modules.py', 'module9', 'm9_hft_test_signals.csv'),
    10: ('Derivatives and hedging', 'nova_options.csv', 'risk_modules.py', 'module10', 'm10_option_prices_greeks.csv'),
    11: ('Conditional capital allocation', 'All supplied datasets', 'run_analysis.py', 'module11', 'm11_board_allocation.csv'),
}
REFERENCES = [
    ('Source brief', 'data/NovaFin Group Capstone Project.docx'),
    ('Current numerical evidence', 'outputs/results.json and the module CSVs named beside each conclusion'),
    ('Scikit learn leakage and preprocessing guidance', 'https://scikit-learn.org/stable/common_pitfalls.html'),
    ('Scikit learn probability calibration', 'https://scikit-learn.org/stable/modules/calibration.html'),
    ('Scikit learn average precision definition', 'https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html'),
    ('SHAP linear explanations and feature dependence', 'https://shap.readthedocs.io/en/latest/generated/shap.LinearExplainer.html'),
]


def clean(value):
    return str(value).replace('₹', 'INR ').replace('—', ' - ').replace('–', '-').replace('\u00a0', ' ')


def fmt(value, digits=4):
    if value is None:
        return 'not defined'
    if isinstance(value, bool):
        return 'Yes' if value else 'No'
    if isinstance(value, str):
        return value
    return f'{value:,.{digits}f}'


def pct(value, digits=2):
    return 'not defined' if value is None else f'{100 * value:,.{digits}f}%'


def pp(value, digits=2):
    return 'not defined' if value is None else f'{100 * value:,.{digits}f} percentage points'


def count(value):
    return f'{int(value):,}'


def paragraph(doc, text, bold=False, style=None):
    p = doc.add_paragraph(style=style)
    r = p.add_run(clean(text))
    r.bold = bold
    return p


def bullet(doc, text):
    return paragraph(doc, text, style='List Bullet')


def heading(doc, text, level=1):
    text = re.sub(r'[^A-Za-z0-9 ]', ' ', clean(text))
    return doc.add_heading(re.sub(r' +', ' ', text).strip(), level)


def note(doc, text):
    p = paragraph(doc, text)
    p.paragraph_format.space_after = Pt(6)
    for r in p.runs:
        r.font.size = Pt(9.5)
    return p


def new_document(title, subtitle):
    d = Document()
    s = d.sections[0]
    s.page_width, s.page_height = Inches(8.5), Inches(11)
    s.top_margin, s.bottom_margin = Inches(.72), Inches(.67)
    s.left_margin, s.right_margin = Inches(.77), Inches(.77)
    s.header_distance, s.footer_distance = Inches(.25), Inches(.28)
    for name in ['Normal', 'List Bullet', 'List Number']:
        st = d.styles[name]
        st.font.name = 'Aptos'
        st.font.size = Pt(11)
        st.font.color.rgb = RGBColor(0, 0, 0)
        st.paragraph_format.line_spacing = 1.07
        st.paragraph_format.space_after = Pt(5)
    for name, size in [('Title', 23), ('Subtitle', 11), ('Heading 1', 15), ('Heading 2', 12.2), ('Heading 3', 11)]:
        st = d.styles[name]
        st.font.name = 'Aptos'
        st.font.size = Pt(size)
        st.font.color.rgb = RGBColor(0, 0, 0)
        st.font.bold = name != 'Subtitle'
        st.font.underline = False
        st.paragraph_format.space_before = Pt(12 if name.startswith('Heading') else 0)
        st.paragraph_format.space_after = Pt(6)
        st.paragraph_format.keep_with_next = True
    # The environment default template can carry a decorative Title border.
    # Remove it explicitly rather than inheriting a rule underneath the title.
    for style in d.styles:
        for border in list(style.element.iter(qn('w:pBdr'))):
            border.getparent().remove(border)
    d.core_properties.title = title
    d.core_properties.subject = 'NovaFin reviewed capstone version 2'
    d.core_properties.author = 'NovaFin capstone project'
    d.add_paragraph(re.sub(r'[^A-Za-z0-9 ]', '', title), 'Title')
    d.add_paragraph(clean(subtitle), 'Subtitle')
    footer = s.footer.paragraphs[0]
    footer.paragraph_format.space_after = Pt(0)
    footer.add_run('NovaFin reviewed capstone | Page ')
    field = OxmlElement('w:fldSimple'); field.set(qn('w:instr'), 'PAGE')
    footer._p.append(field)
    for r in footer.runs:
        r.font.name = 'Aptos'; r.font.size = Pt(9); r.font.color.rgb = RGBColor(0, 0, 0)
    return d


def table(doc, headers, rows, widths=None):
    t = doc.add_table(rows=1, cols=len(headers))
    t.autofit = False
    if widths is None:
        widths = [6.96 / len(headers)] * len(headers)
    for i, width in enumerate(widths):
        t.columns[i].width = Inches(width)
    for i, h in enumerate(headers):
        t.rows[0].cells[i].text = clean(h)
    for values in rows:
        cells = t.add_row().cells
        for i, value in enumerate(values):
            cells[i].text = clean(value)
    numeric_columns = {i for i in range(len(headers)) if rows and all(re.fullmatch(r'[-+0-9,.% ]+', str(row[i])) for row in rows)}
    for ri, row in enumerate(t.rows):
        trpr = row._tr.get_or_add_trPr()
        cant = OxmlElement('w:cantSplit'); trpr.append(cant)
        if ri == 0:
            repeat = OxmlElement('w:tblHeader'); trpr.append(repeat)
        for ci, cell in enumerate(row.cells):
            cell.width = Inches(widths[ci])
            tcpr = cell._tc.get_or_add_tcPr()
            margins = OxmlElement('w:tcMar')
            for side in ['top', 'left', 'bottom', 'right']:
                e = OxmlElement(f'w:{side}'); e.set(qn('w:w'), '80'); e.set(qn('w:type'), 'dxa'); margins.append(e)
            tcpr.append(margins)
            borders = OxmlElement('w:tcBorders')
            for side in ['top', 'left', 'bottom', 'right']:
                e = OxmlElement(f'w:{side}'); e.set(qn('w:val'), 'single'); e.set(qn('w:sz'), '4'); e.set(qn('w:color'), 'D9D9D9'); borders.append(e)
            tcpr.append(borders)
            if ri == 0:
                sh = OxmlElement('w:shd'); sh.set(qn('w:fill'), 'DCE6F1'); tcpr.append(sh)
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(2)
                p.paragraph_format.space_before = Pt(1)
                p.paragraph_format.line_spacing = 1.0
                if ci in numeric_columns:
                    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                if len(rows) <= 5 and ri < len(rows):
                    p.paragraph_format.keep_with_next = True
                for r in p.runs:
                    r.font.name = 'Aptos'; r.font.size = Pt(10); r.font.bold = ri == 0
                    r.font.color.rgb = RGBColor(0, 0, 0)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return t


# Native editable Word math. No screenshots or LaTeX are used for equations.
def mr(text):
    r = OxmlElement('m:r'); t = OxmlElement('m:t'); t.text = text; r.append(t); return r


def append_nodes(parent, content):
    for item in content if isinstance(content, list) else [content]:
        parent.append(mr(item) if isinstance(item, str) else item)


def frac(num, den):
    f = OxmlElement('m:f')
    n = OxmlElement('m:num'); append_nodes(n, num)
    de = OxmlElement('m:den'); append_nodes(de, den)
    f.append(n); f.append(de); return f


def power(base, exp):
    s = OxmlElement('m:sSup'); b = OxmlElement('m:e'); e = OxmlElement('m:sup')
    append_nodes(b, base); append_nodes(e, exp); s.append(b); s.append(e); return s


def summation(lower, upper, content):
    s = OxmlElement('m:nary'); pr = OxmlElement('m:naryPr')
    char = OxmlElement('m:chr'); char.set(qn('m:val'), '∑'); pr.append(char)
    loc = OxmlElement('m:limLoc'); loc.set(qn('m:val'), 'undOvr'); pr.append(loc)
    s.append(pr)
    sub = OxmlElement('m:sub'); append_nodes(sub, lower); s.append(sub)
    sup = OxmlElement('m:sup'); append_nodes(sup, upper); s.append(sup)
    e = OxmlElement('m:e'); append_nodes(e, content); s.append(e)
    return s


def equation(doc, content):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.keep_together = True
    math = OxmlElement('m:oMathPara'); m = OxmlElement('m:oMath')
    append_nodes(m, content); math.append(m); p._p.append(math)


def module_source(doc, n):
    note(doc, f'Evidence: outputs/results.json → modules → {n}; outputs/{INFO[n][4]}; src/{INFO[n][2]}::{INFO[n][3]}. Source scope: original capstone brief in data/.')


def decision(n, m):
    if n == 6:
        return 'Hold equity risk release until source prices are reconciled; use diversified equal weight only as a research benchmark.'
    return m.get('decision_status', m.get('recommendation', m.get('decision', m.get('decision_rule', 'Review current evidence before release.'))))


def equations(doc, n):
    if n == 1:
        equation(doc, ['NPV(success) = −I + ', summation('t = 1', '3', frac('Revenue(t) − Annual cost', power('(1+r)', 't')))])
        equation(doc, ['NPV(failure) = −I + ', frac('0.35I', power('(1+r)', '3'))])
        equation(doc, ['Expected NPV = p × NPV(success) + (1−p) × NPV(failure)'])
        paragraph(doc, 'I is initial investment. Failure salvage arrives at the end of year 3, so it is discounted. The discount rate is max(7%, source interest rate / 100 + 4%). All cash-flow amounts remain in source units.')
    elif n == 2:
        equation(doc, ['ECL = PD × LGD × EAD'])
        equation(doc, ['LGD = clip(1 − ', frac('0.70 × collateral', 'loan amount'), ', 0.10, 0.90)'])
        paragraph(doc, 'EAD is the supplied loan amount. Recovery is a scenario assumption. The unknown default horizon prevents interpreting this as a one-year or lifetime regulatory ECL measure.')
    elif n == 3:
        equation(doc, ['Operational cost = INR 10 000 × FN + INR 500 × FP'])
        paragraph(doc, 'FN is missed fraud and FP is an unnecessary investigation. Search every attainable validation alert set, including flag none and flag all. At equal cost, choose the smaller alert burden. True-positive investigation cost is not included in the assignment cost definition.')
    elif n == 4:
        equation(doc, ['Indicative value at risk = predicted churn probability × predicted CLV'])
        paragraph(doc, 'This is an indicative exposure, not campaign profit. The churn validation gate must pass before this exposure drives targeting. Otherwise rank by predicted CLV for a randomized experiment; realized incremental retention benefit must be measured separately.')
    elif n == 5:
        equation(doc, ['Target at signal close t = ', frac('Close(t+6)', 'Close(t+1)'), ' − 1'])
        paragraph(doc, 'Features become available after the close at t. Execution is delayed to t+1 close and the target ends at t+6 close, a five-session holding window. This deliberately gives one full session for implementation.')
    elif n == 6:
        equation(doc, ['Objective = μᵀw − 4wᵀΣw'])
        equation(doc, ['Σᵢwᵢ = 1;    0 ≤ wᵢ ≤ 0.35'])
        equation(doc, ['α + cΣᵢ|αw(target)ᵢ − w(before)ᵢ| = 1'])
        paragraph(doc, 'μ and covariance use a common five-session scale. Alpha is wealth remaining after transaction costs; c is cost per gross unit traded. Holdings drift with price changes between rebalances. Entry, rebalances and terminal liquidation all pay the same cost.')
    elif n == 7:
        equation(doc, ['Stress gap = (1+a) × outflows − (1−b) × inflows'])
        equation(doc, ['Coverage = ', frac('available buffer', 'positive stress gap')])
        paragraph(doc, 'a is the assumed outflow increase and b the inflow reduction. Coverage is undefined where there is no positive funding need. Shortfall is max(stress gap − buffer, 0), so no arbitrary denominator hides a funding surplus.')
    elif n == 9:
        equation(doc, ['Event proxy = signal × future return − |signal| × (relative spread + fee)'])
        paragraph(doc, 'Signal is +1, 0 or −1. The proxy charges a full relative spread and a round-trip fee. Overlapping events cannot be compounded as portfolio returns; source timestamps do not prove 100 ms execution.')
    elif n == 10:
        equation(doc, ['Call = S N(d₁) − K exp(−rT) N(d₂)'])
        equation(doc, ['d₁ = ', frac('ln(S/K) + (r + σ²/2)T', 'σ√T'), ';    d₂ = d₁ − σ√T'])
        equation(doc, ['Underlying hedge = − option count × multiplier × delta'])
        paragraph(doc, 'This is the European no-dividend Black-Scholes convention. Vega per 1 percentage point is Vega / 100; rho per 1 percentage point is Rho / 100. Theta is exported per calendar day. A one-time delta hedge does not remove gamma, volatility, gap or funding risk.')
    else:
        equation(doc, ['Σ business envelopes = INR 1 000 crore'])
        paragraph(doc, 'Unreleased allocations remain cash within this same total. They are not added as a second liquidity allocation. Budget approval and permission to release funds are separate decisions.')


def metrics(n, m):
    if n in (1, 2):
        t = m['test']
        rows = [('Selected model', m['selected_model']), ('Test observations and positives', f"{count(t['n'])} / {count(t['positive_count'])}"), ('Test ROC AUC', fmt(t['roc_auc'])), ('Test average precision', fmt(t['average_precision'])), ('Test Brier loss', fmt(t['brier']))]
        if n == 1:
            rows += [('Fund / Review / Reject', ' / '.join(count(m['by_decision'].get(k, 0)) for k in ('Fund', 'Review', 'Reject'))), ('Positive base expected NPV', count(m['positive_npv_count']))]
        else:
            rows += [('Cohort ECL divided by EAD', pct(m['weighted_ecl_rate'])), ('Test ECL divided by EAD', pct(m['test_ecl_rate'])), ('Approve / Review / Reject recommendations', ' / '.join(count(m['decisions'].get(k, 0)) for k in ('Approve', 'Review', 'Reject')))]
        return rows
    if n == 3:
        t = m['test_at_selected_threshold']
        return [('Selected model', m['selected_model']), ('Validation selected threshold', fmt(m['threshold_selected_on_validation'], 6)), ('Test observations / fraud labels', f"{count(t['n'])} / {count(t['positive_count'])}"), ('Test average precision', fmt(t['average_precision'])), ('Precision / recall at selected threshold', f"{pct(t['precision'])} / {pct(t['recall'])}"), ('Investigation alerts', count(m['holdout_alert_count'])), ('Model cost / never alert cost', f"INR {fmt(m['holdout_cost_inr'], 0)} / INR {fmt(m['never_flag_cost_inr'], 0)}"), ('Illustrative cost saving', f"INR {fmt(m['cost_savings_inr'], 0)} ({pct(m['cost_savings_fraction'])})")]
    if n == 4:
        t = m['churn_test']; ci = m['churn_test_auc_interval']
        return [('Churn / CLV models', f"{m['churn_model']} / {m['clv_selected']}"), ('Test churn ROC AUC', fmt(t['roc_auc'])), ('AUC 95 percent row bootstrap interval', f"{fmt(ci['lower'])} to {fmt(ci['upper'])}"), ('Test average precision / positives', f"{fmt(t['average_precision'])} / {count(t['positive_count'])}"), ('CLV test MAE in source units', fmt(m['clv_test_mae'], 2)), ('CLV test R squared', fmt(m['clv_test_r2'], 6)), ('Targeting method', m['targeting_method']), ('Demonstration cohort size', count(m['top1000_count']))]
    if n == 5:
        return [('Forecast champion', m['selected_model']), ('ML challenger', m['selected_ml_model']), ('Champion test MAE', fmt(m['test']['mae'], 6)), ('Challenger test MAE', fmt(m['ml_challenger_test']['mae'], 6)), ('Challenger test rank IC', fmt(m['ml_challenger_test']['rank_ic'])), ('Top five / equal weight net total return', f"{pct(m['top5_net_total_return'])} / {pct(m['equal15_net_total_return'])}"), ('Rows with inconsistent OHLC', count(m['quality']['ohlc_inconsistent_rows'])), ('ML passes both validation gates', fmt(m['validation_ml_beats_baseline_mae'] and m['validation_ml_positive_rank_ic']))]
    if n == 6:
        rows = []
        for name, t in m['strategies'].items():
            rows.append((name, f"Net total {pct(t['total_return'])}; Sharpe {fmt(t['sharpe_rf0'], 3)}; drawdown {pct(t['max_drawdown'])}"))
        rows += [('Rebalances / optimization fallbacks', f"{count(m['rebalance_dates'])} / {count(m['solver_fallbacks'])}"), ('ML minus equal weight annualized mean difference interval', ' to '.join(pp(x) for x in m['ml_minus_equal_annualized_mean_difference_95pct_block_interval']))]
        return rows
    if n == 7:
        return [('Selected forecast / ML challenger', f"{m['selected_model']} / {m['selected_ml_model']}"), ('Selected test MAE in source units', fmt(m['test_mae'], 2)), ('Training mean test MAE', fmt(m['test_training_mean_mae'], 2)), ('Persistence test MAE', fmt(m['test_naive_last_gap_mae'], 2)), ('Base stress 95th percentile gap', fmt(m['stressed_gap_p95_source_units'], 2)), ('Minimum positive gap coverage under base stress', f"{fmt(m['buffer_coverage_min_under_stress'], 2)} times"), ('Base stress buffer exceedances', count(m['stress_exceedances']))]
    if n == 9:
        t = m['test_signal_stats']
        return [('Selected classifier', m['selected_model']), ('Test macro F1 / balanced accuracy', f"{fmt(m['test_macro_f1'])} / {fmt(m['test_balanced_accuracy'])}"), ('Selected research threshold', fmt(m['selected_threshold_on_validation'], 2)), ('Test signals / observed events', f"{count(t['signals'])} / {count(t['observed_events'])}"), ('Test trading day clusters', count(t['trading_day_clusters'])), ('Mean net proxy per signal', f"{fmt(t['mean_net_return_per_signal'] * 10000 if t['mean_net_return_per_signal'] is not None else None, 3)} basis points"), ('Repeated stock minute rows', count(m['data_checks']['repeated_stock_minute_rows'])), ('Live trading permitted', fmt(m['live_trading_allowed']))]
    if n == 10:
        h = m['hedge_example']
        return [('Selected method', m['selected_model']), ('Test MAE / RMSE in price units', f"{fmt(m['test']['mae'], 4)} / {fmt(m['test']['rmse'], 4)}"), ('Test observations', count(m['test']['n'])), ('Full-book quotes outside specified bounds', count(m['market_quotes_outside_bs_bounds'])), ('Example option and type', f"{h['Option_ID']} / {h['type']}"), ('Example delta per unit', fmt(h['delta_per_unit'], 6)), ('Hedge underlying units for 100 long option units', fmt(h['underlying_trade_to_delta_neutralize_100_long_options'], 4))]
    return [('Conditional budget in INR crore', count(m['total_crore'])), ('Automatic risk release in INR crore', count(m['automatic_risk_release_crore'])), ('Explicit equity hold in INR crore', count(m['explicit_equity_hold_crore'])), ('Optimization status', 'Managerial scenario; no unique optimum is identifiable')]


def compare(doc, n, m):
    heading(doc, 'Model and decision alternatives', 2)
    if n in (1, 2):
        table(doc, ['Candidate', 'Validation AUC', 'Validation AP', 'Validation Brier'], [[k, fmt(v['roc_auc']), fmt(v['average_precision']), fmt(v['brier'], 6)] for k, v in m['validation'].items()], [2.15, 1.50, 1.55, 1.76])
        paragraph(doc, 'The prior baseline is the training positive rate. Module 1 selects discrimination using validation AUC; Module 2 selects probability quality using validation Brier loss. A small score difference alone is not evidence of a meaningful deployment improvement.')
    elif n == 3:
        table(doc, ['Candidate', 'Validation cost INR', 'Validation alerts', 'Validation AP'], [[k, fmt(v['cost'], 0), count(v['alerts']), fmt(v['average_precision'])] for k, v in m['validation'].items()], [2.05, 1.80, 1.55, 1.56])
        paragraph(doc, f"Isolation Forest test cost at a validation matched alert budget is INR {fmt(m['anomaly_at_validation_matched_budget']['test_cost'], 0)}. It is an unlabeled anomaly comparator; its alert count can drift on test. Flag none and flag all are included in the operational comparison.")
    elif n == 4:
        table(doc, ['Churn candidate', 'Validation AUC', 'Validation AP', 'Validation Brier'], [[k, fmt(v['roc_auc']), fmt(v['average_precision']), fmt(v['brier'], 6)] for k, v in m['churn_validation'].items()], [2.15, 1.5, 1.55, 1.76])
        table(doc, ['CLV candidate', 'Validation MAE', 'Validation R squared'], [[k, fmt(v['mae'], 2), fmt(v['r2'])] for k, v in m['clv_models_validation'].items()], [2.5, 2.20, 2.26])
    elif n in (5, 7):
        tests = m['test_by_model']
        if n == 5:
            table(doc, ['Candidate', 'Validation MAE', 'Test MAE', 'Test rank IC'], [[k, fmt(v['mae'], 6), fmt(tests[k]['mae'], 6), fmt(tests[k]['rank_ic'])] for k, v in m['validation'].items()], [2.15, 1.65, 1.6, 1.56])
            paragraph(doc, 'Constant predictions have no cross-sectional rank correlation. The winning forecast and the ML ranking challenger are different roles; the top-five study never turns a constant forecast into an alleged ML ranking.')
        else:
            table(doc, ['Candidate', 'Validation MAE', 'Test MAE', 'Test R squared'], [[k, fmt(v['mae'], 2), fmt(tests[k]['mae'], 2), fmt(tests[k]['r2'])] for k, v in m['validation'].items()], [2.15, 1.65, 1.6, 1.56])
            paragraph(doc, 'Persistence alone is a weak comparator for this source. The training mean and median are essential controls. The method is frozen using validation MAE; test rows do not decide the winner.')
    elif n == 6:
        table(doc, ['Strategy', 'Net total return', 'Sharpe at zero rf', 'Max drawdown'], [[k, pct(v['total_return']), fmt(v['sharpe_rf0'], 3), pct(v['max_drawdown'])] for k, v in m['strategies'].items()], [2.26, 1.55, 1.6, 1.55])
        table(doc, ['Cost bps', 'Equal weight net', 'Historical net', 'ML net'], [[str(k), *[pct(v[name]['total_return']) for name in ('Equal weight', 'Markowitz (historical)', 'ML-optimized')]] for k, v in m['cost_sensitivity'].items()], [1.25, 1.9, 1.9, 1.91])
        paragraph(doc, 'All strategies use the same cost convention, trading calendar and final liquidation. Base cost was prespecified at 10 bps of buy plus sell notional. The other costs are sensitivities, not a search for the most flattering outcome.')
    elif n == 9:
        table(doc, ['Classifier', 'Validation macro F1', 'Test macro F1', 'Test balanced accuracy'], [[k, fmt(v['macro_f1']), fmt(m['test_model_comparison'][k]['macro_f1']), fmt(m['test_model_comparison'][k]['balanced_accuracy'])] for k, v in m['model_validation'].items()], [1.9, 1.7, 1.65, 1.71])
        paragraph(doc, 'Every classifier receives the same explicit predictor matrix. The separate signal threshold competes against no trade using validation daily means. Classifier score calibration is not established; a 0.60 threshold is an operating score rule, not a proven 60% success probability.')
    elif n == 10:
        table(doc, ['Method', 'Validation MAE', 'Test MAE', 'Test RMSE'], [[k, fmt(v['mae']), fmt(m['test_model_comparison'][k]['mae']), fmt(m['test_model_comparison'][k]['rmse'])] for k, v in m['validation'].items()], [2.15, 1.65, 1.6, 1.56])
        paragraph(doc, 'Ridge and Random Forest learn the market-price residual from the analytical benchmark. Pointwise bounds constrain residual corrections, but do not ensure a complete arbitrage-free surface. Validation MAE selects the method before the retrospective test comparison is read.')
    else:
        table(doc, ['Business envelope', 'INR crore', 'Release status'], [[x['bucket'], count(x['inr_crore']), x['status']] for x in m['allocation']], [2.45, 1.0, 3.51])
        paragraph(doc, m['interim_cash_rule'])


METHOD = {
    1: ('Estimate the probability of Historical_Success, then combine that probability with explicit success and failure cash-flow scenarios. Revenue_Year1 to Revenue_Year3 and Expected_ROI do not enter the classifier because they could encode the outcome or an analyst conclusion. Compare a training-prior baseline, logistic regression and Random Forest using a stratified 60/20/20 split.',
        'The Fund rule is deliberately conservative: validation AUC at least 0.60, a nonconstant selected model, predicted success at least 0.65, Low or Medium source risk, and positive base and adverse expected NPV. Reject when even optimistic expected NPV is nonpositive; otherwise Review. Those are coursework policy thresholds and must be approved by the business.'),
    2: ('Estimate the probability of the supplied Default_Flag using an undated, stratified 60/20/20 split. Remove identifiers and the offered Interest_Rate because its underwriting decision timing is unknown. Compare a training prior, logistic regression, Random Forest and train-only sigmoid-calibrated logistic regression; choose the lowest validation Brier loss.',
        'Approve is an illustrative recommendation only when PD is below 12%, ECL/EAD below 7% and collateral/EAD at least 40%. Reject when PD is at least 30% or ECL/EAD at least 18%; otherwise Review. Recovery scenarios at 50%, 70% and 90% show how much the financial conclusion depends on collateral realization.'),
    3: ('Use complete calendar days for chronological training, validation and test. Within training, the earlier 75% of training dates fit the base estimator and the later 25% fit sigmoid calibration. Amount relative to historical average, hour and weekday are engineered without using the fraud label. IDs are excluded. Label maturity and historical aggregates are assumptions because observation vintages are absent.',
        'Choose both model and exact attainable score threshold by validation operational cost, including never-alert and always-alert cases. A fixed test applies that choice. Compare Isolation Forest at a matched validation alert-rate budget and stress the assumed error costs. This is a queue for investigators, not an automatic account-blocking system.'),
    4: ('Churn classification and CLV regression answer separate questions. Compare prior, logistic, calibrated logistic and forest churn candidates with unweighted probabilities. Compare a training-median CLV baseline, Ridge and forest. The supplied Estimated_CLV is a synthetic target of unknown horizon, not observed lifetime profit.',
        'Before risk-times-value ranking is permitted, churn validation must reach AUC 0.60 and average precision at least 1.2 times the prior baseline. If it fails, use value-only selection for a controlled experiment. Training scores are cross-fitted; segment medians come only from training scores. Customer_ID breaks ranking ties. Current Churn_Flag does not decide eligibility.'),
    5: ('Audit basic financial consistency before modeling. Recompute one-session return, 20-session momentum and volatility from each ticker close; use log volume, ticker and sector. Omit the first 20 sessions and the incoherent OHLC and shared macro fields. The close-only synthetic study is illustrative and does not certify the source prices.',
        'Use a delayed five-session target. The chronological split has six-session purges so training labels end before validation begins and validation labels end before test begins. Compare zero, training mean, Ridge and Random Forest by validation MAE. Preserve a separately named ML challenger to study ranking even if a constant baseline wins.'),
    6: ('At each signal close, use 60 past close-return observations to estimate historical means and covariance; compare equal weight, historical Markowitz and a portfolio using the validation-selected ML challenger. Five-session expected returns and covariance share a time scale. Long-only weights sum to one, with a 35% target cap and checked optimizer feasibility.',
        'Delay execution one full session. Buy shares and allow weights to drift until the next rebalance. Charge costs against actual drifted holdings using the self-financing equation. Charge initial entry and final liquidation. Include initial wealth in drawdown peaks. Report risk, all weights, gross traded notional and a fixed cost sensitivity grid.'),
    7: ('Use end-of-day features to predict the next observed business-day liquidity gap. Remove the final training and validation labels that cross each boundary. Compare training mean, training median, current-gap persistence, Ridge and histogram gradient boosting using validation MAE.',
        'Run accounting stress separately from forecasting: increase outflows and reduce inflows, then compare the resulting positive funding gap with the supplied buffer. Include base, severe and extreme scenarios. This supplementary Module 7 fills the treasury learning objective; the supplied brief has no explicit Module 8 task and none is invented.'),
    9: ('Recompute order-book imbalance, relative spread, depth and microprice deviation from current bid and ask fields. All candidates use the same explicit feature list; future prices, future returns, labels and identifiers are excluded. Split complete trading days into 12 training, 4 validation and 4 retrospective test days.',
        'Choose the classifier by validation macro F1. Choose the confidence score rule using validation equal-day average event proxy and a no-trade alternative. The event proxy charges spread and fees. Minute timestamps and repeated stock-minute observations cannot establish event ordering, 100 ms fills, latency or queue position, so live HFT is blocked.'),
    10: ('Recalculate the analytical European no-dividend benchmark, including expiry and zero-volatility limits. Validate positive spot and strike and nonnegative maturity and volatility. Use a random 60/20/20 cross-sectional split because no quote observation date is supplied; expiry is not a substitute for quote time.',
        'Compare the benchmark with Ridge and Random Forest predictions of market-price residuals. Project residual prices into the specified option bounds and retain flagged source quote violations in the evaluation. Select by validation MAE. Export the selected executable pricing object, prices, split tags and analytical Greeks with explicit units.'),
    11: ('Combine evidence at the policy level: initiatives and credit inform lending gates; fraud informs an investigation pilot; customer analytics informs a randomized contact experiment; equity data defects block release; liquidity remains a separate reserve assessment; derivatives require validated positions and contracts; HFT receives no live allocation.',
        'Preserve the original illustrative business envelopes for continuity. Change release conditions wherever revised evidence changes the decision. AUC, source-unit expected losses and source-unit cash gaps cannot be mechanically converted into crore allocations. The budget is a transparent managerial scenario, not a mathematically identified optimum.'),
}


def interpretation(n, m):
    if n == 1:
        assessment = 'it provides no initiative-level ranking signal' if m['selected_model'] == 'TrainPrior' else 'its prediction must be assessed alongside the validation gate and cash-flow sensitivity'
        return f"The selected {m['selected_model']} has test AUC {fmt(m['test']['roc_auc'])}; {assessment}. There are {count(m['by_decision'].get('Fund', 0))} Fund, {count(m['by_decision'].get('Review', 0))} Review and {count(m['by_decision'].get('Reject', 0))} Reject recommendations. Positive expected NPV counts are {count(m['sensitivity_counts']['positive_adverse'])} adverse, {count(m['sensitivity_counts']['positive_base'])} base and {count(m['sensitivity_counts']['positive_optimistic'])} optimistic. The presentation must distinguish scenario recommendations from real funding authority."
    if n == 2:
        return f"{m['selected_model']} achieves test AUC {fmt(m['test']['roc_auc'])} and Brier loss {fmt(m['test']['brier'])}. The cohort scenario ECL/EAD is {pct(m['weighted_ecl_rate'])}; the separate test slice is {pct(m['test_ecl_rate'])}. Calibration selection differences are small, and discrimination alone does not validate PD horizon or recovery. Use a monitored underwriting pilot with human decisions."
    if n == 3:
        c = m['test_at_selected_threshold']['confusion']
        return f"The frozen rule catches {count(c['tp'])} of {count(c['tp'] + c['fn'])} test fraud labels, misses {count(c['fn'])} and raises {count(c['fp'])} false investigations. Assumed cost is INR {fmt(m['holdout_cost_inr'], 0)}, a saving of INR {fmt(m['cost_savings_inr'], 0)} ({pct(m['cost_savings_fraction'])}) against never alerting. This supports investigation-policy evaluation under the assignment's costs; it does not establish realized bank profit or justify automatic blocking."
    if n == 4:
        t = m['churn_test']; ci = m['churn_test_auc_interval']
        return f"The churn gate passes: {fmt(m['churn_targeting_gate_passed'])}. Test AUC {fmt(t['roc_auc'])} has a bootstrap interval {fmt(ci['lower'])} to {fmt(ci['upper'])}, based on only {count(t['positive_count'])} positive labels. The interval includes chance, so describe insufficient reliable evidence, not proven inverse predictive skill. CLV test R squared {fmt(m['clv_test_r2'], 6)} can reflect the synthetic data generator. The {count(m['top1000_count'])}-record output prioritizes a cohort for the proposed {m['targeting_method'].lower()}; no retention uplift has been measured."
    if n == 5:
        return f"{m['selected_model']} wins the forecast comparison. The {m['selected_ml_model']} challenger has test rank IC {fmt(m['ml_challenger_test']['rank_ic'])}; its top-five net total return is {pct(m['top5_net_total_return'])}, versus {pct(m['equal15_net_total_return'])} for equal weight under the same costs. {count(m['quality']['ohlc_inconsistent_rows'])} source rows fail OHLC consistency. Both data quality and weak incremental evidence support a research-only decision."
    if n == 6:
        s = m['strategies']; ml = next(v for k, v in s.items() if k.startswith('ML'))
        eq = s['Equal weight']; ci = m['ml_minus_equal_annualized_mean_difference_95pct_block_interval']
        return f"Equal weight has net total return {pct(eq['total_return'])} and Sharpe {fmt(eq['sharpe_rf0'], 3)}, versus {pct(ml['total_return'])} and {fmt(ml['sharpe_rf0'], 3)} for the ML portfolio. The 20-session block-bootstrap interval for the ML minus equal weight annualized mean difference is {pp(ci[0])} to {pp(ci[1])}, including zero. This does not demonstrate active ML superiority. Source-price defects still block an equity allocation release; the benchmark result is research evidence only."
    if n == 7:
        return f"{m['selected_model']} wins validation and has test MAE {fmt(m['test_mae'], 2)} source units, compared with persistence {fmt(m['test_naive_last_gap_mae'], 2)} and the training mean {fmt(m['test_training_mean_mae'], 2)}. Beating persistence alone would have overstated ML value. Base stress minimum positive-gap coverage is {fmt(m['buffer_coverage_min_under_stress'], 2)} times with {count(m['stress_exceedances'])} exceedances, under assumed scenarios rather than a regulatory test."
    if n == 9:
        t = m['test_signal_stats']
        return f"{m['selected_model']} produces test macro F1 {fmt(m['test_macro_f1'])}; the selected event policy produces {count(t['signals'])} research signals over {count(t['observed_events'])} events. The four-day sample and minute precision do not establish executable returns. Positive event proxy values are not a portfolio P and L. The live-trading flag is {fmt(m['live_trading_allowed'])}."
    if n == 10:
        return f"{m['selected_model']} wins validation. Its test MAE is {fmt(m['test']['mae'], 4)} price units. {count(m['market_quotes_outside_bs_bounds'])} of {count(m['rows'])} full-book quotes violate the chosen contract bounds, including {count(m['market_quotes_outside_bs_bounds_test'])} of {count(m['test']['n'])} test quotes. These records remain flagged in the comparison. The output is an auditable pricing benchmark and Greek-based hedge example, not evidence of an executable arbitrage trade."
    return f"The envelopes sum to INR {count(m['total_crore'])} crore, with INR {count(m['automatic_risk_release_crore'])} crore of automatic risk release and INR {count(m['explicit_equity_hold_crore'])} crore explicitly held for equity reconciliation. {m['interim_cash_rule']}"


WALKTHROUGH = {
    1: [
        ('Prepare and fit', 'classification_modules.module1 removes target, identifier, projected revenues and Expected_ROI from X. _fit_candidates fits preprocessing on training rows and compares validation AUC; test data do not fit either model or preprocessing.'),
        ('Score and value', 'ml_utils.honest_cohort_scores generates training out-of-fold probabilities and frozen validation/test predictions. scenario_npv discounts success cash flows and failure salvage, then produces base, adverse and optimistic expected values.'),
        ('Decide and export', 'module1 applies the model-reliability and financial gates, saves the scorecard and test predictions, and explains the actual selected model. A constant prior correctly has zero feature SHAP effects.')],
    2: [
        ('Fit probability model', 'classification_modules.module2 drops Interest_Rate from the primary predictors. _fit_candidates compares calibration candidates using validation Brier loss; train-only calibration avoids using validation twice.'),
        ('Convert PD into financial exposure', 'ml_utils.ecl_values calculates bounded scenario LGD and ECL. module2 applies the policy thresholds, reports recovery sensitivities and exports loan identifier proxies, score provenance and manual-review recommendations.'),
        ('Explain the selected estimator', '_explain_selected explains the estimator actually chosen. For a calibrated nonlinear probability pipeline it samples interventional permutation Shapley paths using training background rows and checks additivity. This is not a tree surrogate or a causal explanation.')],
    3: [
        ('Separate fit and calibration', 'classification_modules.module3 calls whole_date_split, divides training dates for base fit and sigmoid calibration, and fits Isolation Forest without fraud labels.'),
        ('Select operational policy', 'ml_utils.optimal_cost_threshold evaluates every achievable validation alert set. operational_cost applies the assignment false-negative and false-positive costs. Validation selects both the candidate model and threshold.'),
        ('Freeze and evaluate', 'The saved artifact includes the model, threshold, features and base cost policy. The test queue, confusion counts and day-bootstrap savings evaluate that frozen policy. Each cost sensitivity scenario selects its own threshold on validation and freezes that scenario threshold before evaluating its test cost.')],
    4: [
        ('Fit two targets', 'classification_modules.module4 fits churn classifiers and separate CLV regressors. The CLV target is removed from X and cannot leak back into its own predictions.'),
        ('Generate honest cohort scores', 'Churn training scores use honest_cohort_scores. CLV training scores use three-fold out-of-fold predictions. Validation/test predictions use the training-fitted selected estimator; provenance and folds distinguish them.'),
        ('Construct controlled ranking', 'The validation gate chooses risk-times-value or CLV-only prioritization. Cross-fitted training medians define four segments. Stable Customer_ID tie breaks produce exactly 1,000 demonstration records without using current churn labels as eligibility.')],
    5: [
        ('Audit and derive features', 'market_modules.prepare_market calls market_quality and recomputes close-only signals per ticker. delayed_forward_return aligns the target to the delayed execution convention.'),
        ('Purge and compare', 'purge_split_dates prevents future label overlap at both model split boundaries. module5_6 compares two simple baselines with Ridge and forest, selecting a forecast champion and a separately named ML challenger.'),
        ('Export rankings', 'm5_market_predictions.csv records dated predictions and future targets; m5_rebalance_rankings.csv records every stock rank at each signal and execution date. A constant forecast has no rank IC.')],
    6: [
        ('Solve feasible weights', 'market_modules.solve_weights optimizes historical or ML expected return with covariance risk under full investment, no shorts and a target concentration cap. It verifies the solution and falls back to equal weight if infeasible.'),
        ('Trade and carry shares', 'rebalance_after_cost solves the exact remaining-wealth equation. hold_without_rebalancing updates portfolio value and drifted weights from fixed shares; simulate_schedule executes delayed target events and final liquidation.'),
        ('Evaluate comparable paths', 'performance includes initial wealth for drawdown, annualized net return, zero-risk-free Sharpe and empirical daily VaR/ES. m6_all_weights.csv and daily returns make turnover and path calculations reviewable.')],
    7: [
        ('Construct next-day forecast', 'market_modules.module7 orders dates, builds lagged and rolling features and purges target crossings at train/validation/test boundaries.'),
        ('Compare against proper controls', 'The model selector includes training mean and median as well as persistence, Ridge and histogram gradient boosting. All test-model results are diagnostic after validation selection.'),
        ('Apply accounting stress', 'stressed_coverage leaves coverage undefined for a nonpositive gap, reports no-funding-need status and computes shortfall directly. The holdout and scenario CSVs expose base, severe and extreme stress assumptions.')],
    9: [
        ('Build current book predictors', 'risk_modules.build_hft_features recomputes current-book variables and returns one explicit feature matrix shared by all candidate classifiers. Future prices and returns are target evidence only.'),
        ('Select model and operating rule', 'module9 compares classifiers on whole-date partitions. hft_signals and select_hft_policy evaluate score thresholds and a no-trade option using validation daily proxy means.'),
        ('Report research limits', 'event_returns and _signal_summary deduct spread/fees and aggregate by day. The outputs include signal provenance, confusion statistics, daily diagnostics and a live_trading_allowed=False gate.')],
    10: [
        ('Calculate benchmark and limits', 'risk_modules.black_scholes_greeks handles ordinary, expiry and zero-volatility cases. option_bounds checks the no-dividend European contract limits and flags inconsistent source quotes.'),
        ('Fit corrections and freeze', 'module10 compares BS only with residual regressors on cross-sectional validation. The persisted models/m10_option_pricer.joblib applies the selected method and price bounds in an executable pricing object.'),
        ('Export prices and Greek units', 'm10_option_prices_greeks.csv includes selected prices, method, split/provenance, quote flags and analytical Greeks. m10_pricing_configuration.json explains units; the hedge example multiplies option count, contract multiplier and delta.')],
    11: [
        ('Read evidence', 'run_analysis.module11 reads the module-level decision evidence. No person-level merge is fabricated between customer analytics and nonmatching credit or transaction identifiers.'),
        ('Apply policy conditions', 'It writes the previously proposed business envelopes with revised gates for lending, fraud, retention, equity, treasury, hedging and HFT. It does not fit a return-on-capital response or solve a false capital optimum.'),
        ('Enforce budget accounting', 'The amounts sum to the single Board budget. Automatic risk release is zero. Any unreleased envelope stays cash inside that same budget; m11_board_allocation.csv records amount, status and reason.')],
}


def questions(n, m):
    common = ('Is this a new blind or prospective test', 'No. The earlier project had already inspected these holdouts. The revised code freezes selections on validation and re-evaluates retained test rows, but this is retrospective regression evidence. A fresh external or prospective sample is still needed.')
    specific = {
        1: [('Why is a simple prior an acceptable winner', f"The observed validation comparison selected {m.get('selected_model')}. A baseline is a required control. A constant prior predicts prevalence rather than initiative-specific success, so it cannot authorize individual funding."), ('Why can a high success probability still have negative NPV', 'Probability and cash-flow scale are different. An expensive project with weak net cash inflows can destroy value even if success is likely. The failure scenario loses most of the initial investment and its salvage is discounted.'), ('What would change the decision', 'Verified cash-flow projections, a stated source currency, credible salvage and discount assumptions, and a new prospective sample with reliable incremental prediction could change the financial and model gates.')],
        2: [('Does AUC show that a PD is calibrated', 'No. AUC measures ordering. Brier loss, probability bins and observed default rates assess a different property. A PD also requires a defined observation and default horizon.'), ('What exactly does the SHAP chart explain', 'It explains the actual chosen estimator at its stated output scale. The current calibrated probability model uses sampled interventional permutation Shapley paths with training backgrounds. Additivity checks arithmetic consistency, not causality or independence.'), ('Why omit the offered interest rate', 'The source does not say whether the offered rate was determined before or after a prior risk decision. Excluding it is a timing judgment. The test ablation is diagnostic and did not choose the primary feature set.')],
        3: [('Why choose a cost based threshold', 'A score cutoff is an operating policy. The assignment values a missed fraud at twenty times a false investigation, so the cost-minimizing alert set can require a much lower threshold. Validation chooses it; the test does not.'), ('Can you call the saving bank profit', 'No. It is a retrospective reduction in the specified FN and FP cost function. Loss amounts, investigator capacity, true-positive cost, customer friction and delayed labels could change realized economics.'), ('Why compare Isolation Forest at a matched budget', 'Anomaly scores and supervised probabilities are on different scales. Matching the validation alert-rate budget compares methods at a similar investigation burden, although drift can change the test alert count.')],
        4: [('Why not target the highest churn score', 'The validation evidence fails the predeclared churn gate. A value-focused randomized experiment is defensible; claiming accurate churn prioritization or retention uplift is not.'), ('Does nearly perfect CLV R squared prove business value', 'No. Estimated_CLV is a supplied synthetic formula-like target of unknown horizon. Accurate reproduction may reveal how the data was generated. It is not evidence of future lifetime profit.'), ('Are already churned customers excluded from the list', 'Current churn labels never determine eligibility because that would leak the outcome. The file lacks a dated active-customer flag, so the list represents an assumed historical pre-outcome cohort and must not be used as a live mailing list.')],
        5: [('Why does the target begin at t plus 1', 'Features use the complete close at t. One full session is reserved before execution at t+1 close. Returns then run for five sessions through t+6, matching the portfolio holding window.'), ('Why is rank IC undefined for the champion', 'A constant forecast assigns the same prediction to every stock, so cross-sectional rank correlation is mathematically undefined. The separately named ML challenger supplies the ranking study.'), ('Can close-only features fix the source data', 'No. Excluding defective OHLC and inconsistent macro fields avoids using known bad predictors, but it does not validate close prices, corporate actions, survivorship or execution. Equity release remains gated.')],
        6: [('Why must portfolio weights drift', 'If shares are held constant, a rising stock becomes a larger fraction of portfolio value. Keeping weights fixed every day silently assumes daily trading. The revised engine trades only at scheduled events and uses drifted holdings for turnover.'), ('Why solve for remaining wealth after fees', 'The target allocation uses wealth after transaction costs, while fees depend on the actual trade from existing holdings. Solving both together prevents spending more cash than exists and makes all benchmarks comparable.'), ('Does equal weight winning prove it is best for a real bank', 'No. It is the strongest observed research benchmark here. The universe is synthetic, source prices have defects, costs are assumed and the difference interval is broad. It does not identify a production investment mandate.')],
        7: [('Why is the persistence baseline not enough', 'The next gap in this source is not strongly predictable from the latest gap. A model can beat persistence without beating a constant. Training mean and median are stronger controls that reveal whether complexity adds value.'), ('Is the coverage number an LCR', 'No. It divides a supplied buffer by an assumed positive same-day stress gap. It is not a verified regulatory liquidity coverage ratio or a 30-day cumulative funding model.'), ('What happens when the stress gap is zero or negative', 'There is no positive funding requirement under that scenario. Coverage is left undefined and shortfall is zero. An arbitrary denominator would create a misleading large ratio.')],
        9: [('Why prohibit live HFT if the proxy is positive', 'The data record only minute timestamps and omit fills, latency, queue position and reliable 100 ms ordering. Event economics are an unexecuted research diagnostic, not realizable portfolio P and L.'), ('Why use macro F1', 'It gives each direction class equal weight, so predicting only a common direction does not appear successful because of class size. Balanced accuracy and per-class confusion diagnostics provide further checks.'), ('Why not compound all event returns', 'Events can overlap and the file does not define capital, order sequence or inventory. Compounding them invents independent executable trades. The report uses day-level event-proxy summaries instead.')],
        10: [('What does a residual model learn', 'It predicts Market_Price minus the analytical benchmark from observed contract inputs. A correction only adds value if its validation errors improve on the benchmark without relying on unavailable quote information.'), ('What does buying the delta hedge accomplish', 'For a long put with negative delta, buying underlying offsets first-order directional exposure locally. Gamma, volatility, rate changes, jumps and rehedging costs remain. Actual trade size requires a verified contract multiplier.'), ('Why retain market quotes outside bounds', 'Silently deleting them would change the evaluation population. They are flagged so the reader can see how inconsistent source quotes affect errors. The bounds themselves depend on the assumed contract specification.')],
        11: [('Is the capital split mathematically optimal', 'No. The source files lack comparable marginal returns on incremental capital, common verified currency scales and explicit enterprise constraints. The split is a transparent managerial scenario with evidence-based release gates.'), ('Where does held capital go', 'It remains cash or liquid reserves within the same INR 1,000 crore total. Holding the equity envelope does not add another INR 90 crore on top of the budget.'), ('What is the first Board action', 'Approve the conditional envelope and named validation work, not automatic deployment. Assign owners, define outcome horizons and units, and release funds only after the relevant data and pilot gate passes.')],
    }
    return specific[n] + [common]


def references(doc):
    heading(doc, 'Sources and further reading')
    paragraph(doc, 'Project-specific facts come from the supplied brief and the current output ledger. External methodology references explain validation, calibration, metric definitions and attribution assumptions; they are not evidence of NovaFin performance.')
    for label, target in REFERENCES:
        note(doc, f'{label}: {target}')


def glossary(doc):
    table(doc, ['Term', 'Meaning and interpretation'], [
        ('ROC AUC', 'Ranking discrimination; chance is 0.5. It does not measure calibration or financial value.'),
        ('Average precision', 'Precision weighted by recall increments, using sklearn average_precision_score. Compare with prevalence; this is not trapezoidal PR area.'),
        ('Brier loss', 'Mean squared probability error. Lower is better; compare with the training-prior baseline.'),
        ('MAE and RMSE', 'Absolute and squared-error summaries in target units. RMSE penalizes large errors more strongly.'),
        ('Rank IC', 'Daily cross-sectional Spearman correlation with future returns. It is undefined for constant forecasts.'),
        ('PD LGD EAD ECL', 'Default probability, loss given default, exposure at default and their product. Horizon and recovery assumptions matter.'),
        ('Sharpe and drawdown', 'Annualized mean daily return over volatility at zero risk-free rate; loss from prior wealth peak including initial capital.'),
        ('VaR and expected shortfall', 'Empirical one-day loss quantile and mean tail loss, not regulatory capital estimates.'),
        ('Delta gamma vega', 'Price direction, change in delta and volatility sensitivity. State Greek units and contract multiplier.')
    ], [1.55, 5.41])


def guide(n, m, metadata):
    title = f'Module {n} Decision and Presentation Guide'
    d = new_document(title, INFO[n][0] + ' | Reviewed version 2 | Decisions, code and presentation understanding')
    heading(d, '1 Business question and decision')
    paragraph(d, decision(n, m), bold=True)
    paragraph(d, f'Input: {INFO[n][1]}. Implementation: src/{INFO[n][2]}::{INFO[n][3]}. Primary scorecard: outputs/{INFO[n][4]}.')
    paragraph(d, interpretation(n, m))
    heading(d, '2 Current evidence')
    table(d, ['Evidence item', 'Current result'], metrics(n, m), [3.12, 3.84])
    note(d, metadata['evaluation'])
    compare(d, n, m)
    module_source(d, n)
    heading(d, '3 Method and why this choice')
    for s in METHOD[n]: paragraph(d, s)
    heading(d, '4 Financial logic and units')
    equations(d, n)
    heading(d, '5 Walk through the code')
    for label, explanation in WALKTHROUGH[n]:
        heading(d, label, 2); paragraph(d, explanation)
    heading(d, '6 Assumptions and limits that affect the decision')
    for a in m.get('assumptions', []): bullet(d, a)
    if n in (1, 2):
        e = m['explainability']
        paragraph(d, f"Current explanation method: {e['method']}. Output scale: {e['output_scale']}; sample size {count(e['sample_size'])}; maximum additivity error {e['additivity_max_error']:.3g}. {e['limitations']}")
    if n == 7:
        table(d, ['Stress scenario', 'Gap 95th percentile', 'Min coverage', 'Exceedances'], [[x['Scenario'], fmt(x['Gap_95th_Percentile'], 2), fmt(x['Minimum_Coverage_Positive_Gap'], 2), count(x['Buffer_Exceedances'])] for x in m['stress_scenarios']], [2.0, 1.8, 1.6, 1.56])
    if n == 11:
        for item in m['allocation']:
            bullet(d, f"{item['bucket']}: {item['reason']}.")
    heading(d, '7 Presentation script')
    paragraph(d, f"Our question in Module {n} is how {INFO[n][0].lower()} should affect the Board decision. {interpretation(n, m)} The method connects a prediction or benchmark to an explicit financial metric and a review gate. Our recommendation is: {decision(n, m)}")
    heading(d, '8 Questions to prepare')
    for q, a in questions(n, m): heading(d, q, 2); paragraph(d, a)
    heading(d, '9 What to open during a demonstration')
    paragraph(d, f"Start with outputs/results.json at modules/{n}, then open outputs/{INFO[n][4]} and identify one row's inputs, output and provenance. Follow the corresponding function in src/{INFO[n][2]}. Explain which quantities are estimated, which are observed synthetic labels and which are managerial assumptions.")
    module_source(d, n)
    note(d, 'Methodology references: scikit-learn.org/stable/common_pitfalls.html; scikit-learn.org/stable/modules/calibration.html; scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html. Selected-model attribution background: shap.readthedocs.io/en/latest/generated/shap.LinearExplainer.html. All reported metrics are generated from the current local evidence ledger.')
    path = GUIDES / f'Module_{n}_Decision_and_Presentation_Guide.docx'
    d.save(path); return path


def report(r):
    mods = r['modules']; meta = r['metadata']; board = mods['11']
    d = new_document('NovaFin Detailed Capstone Report', 'ML in finance | Reviewed version 2 | Evidence, financial decisions and conditional capital plan')
    heading(d, '1 Executive decision')
    paragraph(d, f"Preserve the illustrative INR {count(board['total_crore'])} crore business envelopes, with INR {count(board['automatic_risk_release_crore'])} crore automatically released to risk. Fund release is conditional on the specific validation and operational gates below. This revision improves the reliability of the evidence and changes decisions where the original claims were too strong.", bold=True)
    paragraph(d, board['decision_rule'])
    compare(d, 11, board)
    paragraph(d, f"The current validation choices are {mods['1']['selected_model']} for initiative classification, {mods['5']['selected_model']} for equity forecasting, and {mods['7']['selected_model']} for liquidity forecasting. The fraud decision is: {mods['3']['decision_status']}. The customer policy is: {mods['4']['targeting_method']}. Equity data require reconciliation, and HFT execution remains gated by timestamp and fill evidence. The capstone demonstrates decision discipline as well as modeling.")
    module_source(d, 11)
    heading(d, '2 Scope and source quality').paragraph_format.page_break_before = True
    paragraph(d, 'The original brief asks for an integrated chain from data to ML prediction, financial metric, risk assessment and business decision. This package covers Modules 1 to 6, supplementary treasury Module 7, and Modules 9 to 11. The brief skips explicit Module 7 and Module 8 instructions but supplies liquidity data and requires liquidity analysis. No invented Module 8 requirement is claimed.')
    table(d, ['Source dataset', 'Rows', 'Columns', 'Missing cells'], [[k, count(v['rows']), count(v['columns']), count(v['missing_cells'])] for k, v in r['data_quality'].items()], [3.37, 1.1, 1.1, 1.39])
    paragraph(d, 'All files are synthetic course inputs. No missing cells does not imply valid financial semantics. The market audit identifies incoherent OHLC and supposedly shared macro fields, the HFT clock lacks 100 ms ordering, and options lack observation dates. Those issues govern use of the outputs.')
    paragraph(d, 'Customer analytics identifiers do not overlap the loan and transaction identifier ranges. The integration is at Board policy level; the project does not invent person-level joins. Source monetary units are not reliably mapped to the Board crore budget. Source hashes and code hashes in the manifest tie the evidence to this reviewed run.')
    note(d, 'Sources: original brief; outputs/results.json → data_quality and metadata.identity_join_checks; outputs/source_manifest.json; outputs/m5_market_quality.json.')
    heading(d, '3 Validation and interpretation rules')
    paragraph(d, meta['evaluation'], bold=True)
    for text in [
        'Training fits estimators, imputers, scaling and category encoders. Calibration uses training-only folds or a later training block. Validation selects the model and any operating threshold. Retained test rows are evaluated after those choices; they are not fresh unseen external evidence because earlier project work had viewed them.',
        'Whole-cohort decision scorecards distinguish cross-fitted training scores, validation scores and test scores. Cross-fitting means a training row receives a prediction from a fold model that did not fit its own label. It reduces resubstitution optimism but is not equivalent to an independent prospective deployment cohort.',
        'Dated transaction and HFT data split by complete dates. Equity targets are purged by six sessions; next-day liquidity labels are purged at boundaries. Undated initiative, loan, customer and option records use cross-sectional splits, so time-forward performance is not established.',
        'Simple baselines participate in selection. Probability metrics, ranking metrics and financial operating costs answer different questions. Model complexity has no automatic preference. Average precision means sklearn average_precision_score; legacy pr_auc JSON aliases do not denote trapezoidal area.',
        'Selected-model explanations describe the estimator actually chosen. Probability SHAP for a calibrated model uses sampled interventional permutation paths. An uncalibrated linear log-odds pipeline can use the closed-form linear attribution identity. Independence assumptions, Monte Carlo approximation and feature correlation limit causal interpretation.',
        'Bootstrap intervals are descriptive and conditional on fitted models. They do not include all model-selection uncertainty. Financial scenarios and cost sensitivities are assumptions, not statistical confidence bounds. Small positive-class and trading-day samples require particular restraint.'
    ]: paragraph(d, text)
    heading(d, '4 Metrics the reader should understand')
    glossary(d)
    for n in ORDER[:-1]:
        m = mods[str(n)]
        heading(d, f'Module {n} {INFO[n][0]}')
        paragraph(d, decision(n, m), bold=True)
        for text in METHOD[n]: paragraph(d, text)
        heading(d, 'Current evidence', 2)
        table(d, ['Evidence item', 'Current result'], metrics(n, m), [3.12, 3.84])
        paragraph(d, interpretation(n, m))
        compare(d, n, m)
        heading(d, 'Financial interpretation', 2)
        equations(d, n)
        if n == 1:
            paragraph(d, f"Exploratory correlations are {fmt(m['eda_correlations']['growth_vs_roi'])} for growth versus ROI and {fmt(m['eda_correlations']['investment_vs_success'])} for investment versus historical success. These are descriptive source relationships. The selected explanation is {m['explainability']['method']}; it does not invent feature importance for the constant prior.")
        elif n == 2:
            e = m['explainability']
            paragraph(d, f"Actual explanation: {e['method']}; scale {e['output_scale']}; {count(e['sample_size'])} observations; additivity maximum error {e['additivity_max_error']:.3g}. High absolute attribution is model influence, not a causal determinant or fairness certificate.")
            table(d, ['Recovery assumption', 'Cohort ECL source units', 'ECL over EAD'], [[pct(v['collateral_recovery']), fmt(v['ecl_source_units'], 0), pct(v['ecl_over_ead'])] for v in m['ecl_sensitivity']], [2.0, 2.75, 2.21])
            note(d, 'Supporting outputs: m2_calibration.csv, m2_shap_importance.csv, m2_shap_local.csv and m2_ecl_sensitivity.csv in outputs/.')
        elif n == 3:
            ci = m['savings_day_bootstrap_interval']
            paragraph(d, f"The conditional day-bootstrap saving interval is INR {fmt(ci['lower'], 0)} to INR {fmt(ci['upper'], 0)} across {count(ci['days'])} test days. This describes uncertainty within the retrospective cost experiment; it does not include label latency or policy-selection uncertainty.")
            table(d, ['Miss cost INR', 'False alert cost INR', 'Selected threshold', 'Test cost INR'], [[count(v['miss_cost']), count(v['false_cost']), fmt(v['validation_threshold'], 5), fmt(v['test_cost'], 0)] for v in m['cost_sensitivity']], [1.5, 1.7, 1.8, 1.96])
        elif n == 4:
            paragraph(d, f"The four segments contain: {', '.join(k + ' ' + count(v) for k, v in m['segments'].items())}. Segment labels describe a proposed relationship-management policy, not established treatment effects. The test top-quintile churn capture is {pct(m['test_top20pct_churn_capture'])}, and a fresh randomized campaign is needed to estimate incremental benefit.")
        elif n == 5:
            table(d, ['Excluded shared field', 'Dates with conflicting values'], [[k, count(v['dates_with_multiple_values'])] for k, v in m['quality']['macro_cross_section_consistency'].items()], [3.6, 3.36])
            paragraph(d, 'The baseline forecast and the ML challenger retain distinct names throughout the code and exports. A positive synthetic equity curve is not evidence of executable alpha, and excluding bad predictors does not repair an unverified market source.')
        elif n == 6:
            table(d, ['Strategy', 'Daily loss VaR 95 percent', 'Daily expected shortfall'], [[k, pct(v['historical_var_95_daily']), pct(v['historical_expected_shortfall_95_daily'])] for k, v in m['strategies'].items()], [2.55, 2.2, 2.21])
            chart = ROOT / 'charts' / 'm6_portfolios.png'
            if chart.exists():
                d.add_picture(str(chart), width=Inches(6.5))
                note(d, 'Figure: synthetic retrospective wealth paths from the revised drift and cost engine. Source: charts/m6_portfolios.png and outputs/m6_equity_curves.csv. Initial wealth and terminal liquidation are included.')
        elif n == 7:
            table(d, ['Scenario', 'Gap 95th percentile', 'Min positive gap coverage', 'Exceedances'], [[v['Scenario'], fmt(v['Gap_95th_Percentile'], 2), fmt(v['Minimum_Coverage_Positive_Gap'], 2), count(v['Buffer_Exceedances'])] for v in m['stress_scenarios']], [1.8, 1.8, 1.95, 1.41])
            paragraph(d, 'The reserve recommendation comes from treasury policy and verified cash-flow horizons, not from a fabricated conversion of the source buffer into INR crore. Strong coverage in the synthetic scenarios does not remove the need to model cumulative funding, concentration and intraday stress.')
        elif n == 9:
            t = m['test_signal_stats']
            paragraph(d, f"The interval across {count(t['trading_day_clusters'])} test-day clusters is {fmt(t['day_mean_approximate_95pct_interval'][0] * 10000, 3)} to {fmt(t['day_mean_approximate_95pct_interval'][1] * 10000, 3)} basis points per observed event. The daily proxy denominator includes nontraded events. The very small number of days and missing execution information prevent a stable trading-performance claim.")
        elif n == 10:
            h = m['hedge_example']
            paragraph(d, f"Example option {h['Option_ID']} is a {h['type']} with delta {fmt(h['delta_per_unit'], 6)}. For 100 long option units and assumed multiplier {h['contract_multiplier_assumed']}, the offset is {fmt(h['underlying_trade_to_delta_neutralize_100_long_options'], 4)} underlying units; positive means buy. Gamma is {fmt(h['gamma_per_unit'], 8)}, vega per 1 percentage point is {fmt(h['vega_per_1pct_per_option_unit'], 4)}, theta per calendar day is {fmt(h['theta_per_calendar_day_per_option_unit'], 6)}, and rho per 1 percentage point is {fmt(h['rho_per_1pct_per_option_unit'], 4)}. These are analytical benchmark Greeks.")
        heading(d, 'Assumptions and remaining decision gate', 2)
        for a in m.get('assumptions', [])[:4]: bullet(d, a)
        paragraph(d, 'See the separate module guide for all assumptions, code walkthrough and viva questions; use the CSVs for row-level evidence.')
        module_source(d, n)
    heading(d, 'Module 11 Integrated capital release decision')
    paragraph(d, interpretation(11, board))
    for item in board['allocation']:
        heading(d, item['bucket'], 2)
        paragraph(d, f"Envelope: INR {count(item['inr_crore'])} crore. Status: {item['status']}. Release gate: {item['reason']}.")
    heading(d, 'Execution and governance sequence', 2)
    for s in [
        'Confirm data definitions first: source monetary units, PD horizon, cash-flow vintage, option contract specifications and observation clocks. Resolve market OHLC and shared-macro inconsistencies before any equity risk release.',
        'Run prospective shadow decisions with named owners. Credit stays under manual underwriting; fraud stays an investigation queue; customer retention starts with a randomized value-focused experiment. Record costs, capacity, overrides and outcome maturity.',
        'Specify release criteria before observing the next sample. Measure calibration and loss outcomes for credit, realized review costs and customer friction for fraud, incremental contact profit for retention, and executable net returns for investment research.',
        'Govern changes through versioned data, source and model artifacts, access controls and independent review. Track missingness, feature drift, probability calibration, review burden, realized loss and deviations from assumptions.',
        'Keep unreleased money in liquid holdings inside the approved budget. Revisit envelopes only when new comparable capital-response evidence or strategic priorities justify a managerial change.'
    ]: paragraph(d, s)
    heading(d, 'What the work establishes and what it leaves open', 2)
    paragraph(d, 'The reviewed project provides executable, auditable coursework analysis; explicit comparison baselines; corrected time alignment and portfolio accounting; selected-model attribution; transparent financial scenarios; and a budget with release gates. It does not establish causal campaign uplift, regulatory impairment, production PD horizons, an arbitrage-free pricing surface, verified equity alpha or executable HFT returns.')
    module_source(d, 11)
    references(d)
    path = DOCS / 'NovaFin_Detailed_Capstone_Report.docx'; d.save(path); return path


def code_guide(r):
    d = new_document('Reproducibility and Code Guide', 'How to run the reviewed project and understand each function and output')
    heading(d, '1 Where the code is')
    paragraph(d, 'The runnable project is the complete extracted project folder. Start at src/run_analysis.py. It imports classification_modules.py, market_modules.py, risk_modules.py and ml_utils.py; downloading only the entry script is insufficient. The notebook uses the same source files and does not hide a second analysis implementation.', bold=True)
    heading(d, '2 Run the project')
    for text in [
        'Extract NovaFin_Capstone_Complete.zip. Open a terminal in the folder containing data/, src/, tests/ and requirements.txt.',
        'Create an isolated Python environment, then install: python -m pip install -r requirements.txt',
        'Run the analysis: python src/run_analysis.py',
        'Run the focused verification suite: python -m unittest discover -s tests -v',
        'Rebuild the Word documents from the current results: python src/make_documents.py',
        'Read README.md for the presentation build command and artifact-tool requirements. The revised presentation source is src/build_presentation.mjs.',
        'For Colab, open NovaFin_Colab_Notebook.ipynb and follow its upload and extraction steps. Keep the full project package together so imports, data paths and model definitions resolve.'
    ]: paragraph(d, text, style='List Number')
    paragraph(d, 'The scripts operate on local synthetic inputs and write local outputs. No outreach, loan approval, trading order or capital transfer is sent. Rebuilding the analysis overwrites generated analysis outputs; keep a copy of the delivered version if comparing revisions.')
    heading(d, '3 Reproduction environment')
    table(d, ['Component', 'Verified run version'], [('Python', r['metadata']['python'])] + list(r['metadata']['packages'].items()), [2.6, 4.36])
    paragraph(d, 'requirements.txt pins the analysis dependencies used in the reviewed run. Numerical libraries, operating systems and solvers can produce small floating-point differences. The fixed random seed and persisted source hashes support repeatability; no claim of byte-identical Word or presentation archives is made.')
    heading(d, '4 Files and responsibilities')
    table(d, ['Path', 'Role'], [
        ('data/', 'Original synthetic files and source assignment. Do not alter inputs to improve reported metrics.'),
        ('src/run_analysis.py', 'Explicit configuration, module orchestration, audit ledger, budget gates and source fingerprints. Importing it does not launch the analysis.'),
        ('src/classification_modules.py', 'Modules 1 to 4: initiative, credit, fraud and customer analytics.'),
        ('src/ml_utils.py', 'Split helpers, probability metrics, exact cost search, cross-fitted scores, NPV, ECL and attribution identities.'),
        ('src/market_modules.py', 'Equity features, delayed labels, purged splits, self-financing portfolios and liquidity stress.'),
        ('src/risk_modules.py', 'HFT predictor and signal study; option benchmark, residual pricing and Greeks.'),
        ('outputs/results.json', 'Single numerical evidence ledger for report and module documents.'),
        ('outputs/source_manifest.json', 'Input and analysis-code fingerprints and identity-join checks.'),
        ('outputs/m*.csv', 'Predictions, decisions, provenance, calibrations, sensitivities, weights and other detailed evidence.'),
        ('models/', 'Serialized selected estimators or policy objects for coursework reproduction. Load only trusted artifacts.'),
        ('tests/', 'Focused correctness checks for splits, financial accounting, metrics, option limits and source contract behavior.'),
        ('docs/ and charts/', 'Generated report, study guides and explanatory figures.'),
    ], [2.5, 4.46])
    heading(d, '5 What score provenance means')
    table(d, ['Evidence group', 'How it is produced and how to use it'], [
        ('Cross-fitted training scores', 'Each row is predicted by a fold model that excluded its own label. Useful for a less optimistic historical cohort scorecard; still part of development and not independent external evaluation.'),
        ('Validation predictions', 'Training-fitted models predict these rows. Their metrics choose the model, threshold or policy. They cannot serve as an untouched final test.'),
        ('Retrospective test predictions', 'The selected development policy is frozen and applied to retained test rows. These rows were already viewed in the earlier project, so their reuse is explicitly retrospective.'),
        ('Full-book pricing or score outputs', 'May mix training, validation and test rows. Check split/provenance before interpreting errors. Use the separate test output for the stated evaluation metric.'),
    ], [2.3, 4.66])
    heading(d, '6 Module walkthroughs')
    for n in ORDER:
        heading(d, f'Module {n} {INFO[n][0]}', 2)
        paragraph(d, f"Entry point: src/{INFO[n][2]}::{INFO[n][3]}. Current decision: {decision(n, r['modules'][str(n)])}")
        for label, text in WALKTHROUGH[n]: paragraph(d, label + '. ' + text)
        note(d, f"Primary output: outputs/{INFO[n][4]}. Current metrics: outputs/results.json → modules → {n}.")
    heading(d, '7 Understanding the financial helpers')
    for n in [1, 2, 3, 5, 6, 7, 9, 10]:
        heading(d, f'Module {n} calculation', 2); equations(d, n)
    heading(d, '8 Verification and debugging')
    paragraph(d, 'Read validation_tests.log for the delivered verification record. The tests target meaningful risks: target alignment and purging, self-financing and drift, first-period drawdown, threshold tie handling, monetary domains, option limits and Greek units. Passing unit tests does not establish economic validity or future performance.')
    notebook_check = ROOT / 'outputs' / 'notebook_verification.json'
    if notebook_check.exists():
        v = json.loads(notebook_check.read_text())
        paragraph(d, f"Notebook verification status: {v['status']}. All {count(v['code_cells_executed_in_order'])} Python code cells ran in order in an isolated local copy, including the complete analysis and {count(v['included_regression_tests_passed'])} regression checks. Categorical results matched, and numerical results matched within relative tolerance {v['relative_tolerance']:.0e} and absolute tolerance {v['absolute_tolerance']:.0e}. This verifies the notebook's Python workflow locally, not an actual hosted Colab session. Evidence: outputs/notebook_verification.json records the exact run and floating-point differences.")
    for s in [
        'If an import fails, verify the complete src/ directory was extracted and the installed Python matches the environment used for dependency installation.',
        'If a required column or domain check fails, inspect the source schema and units. Do not silently rename labels, fill impossible financial values or remove inconvenient records without documenting the source change.',
        'If a model metric changes, compare outputs/source_manifest.json, split records, seed and package versions before interpreting an economic difference.',
        'If a constant model wins, keep it. Undefined rank IC for a constant forecast is expected, and should never be replaced with zero to imply a meaningful ranking.',
        'For NaN liquidity coverage, check whether there is no positive funding gap. That is an explicit economic status rather than a broken formula.',
        'For a new dataset or feature, state its observation time first, then update schema checks and features, preserve the split logic, run focused tests and obtain genuinely new evaluation data.'
    ]: bullet(d, s)
    heading(d, '9 Metrics and presentation language')
    glossary(d)
    paragraph(d, r['metadata']['evaluation'])
    references(d)
    path = DOCS / 'Reproducibility_and_Code_Guide.docx'; d.save(path); return path


def viva(r):
    mods = r['modules']; board = mods['11']
    d = new_document('Presentation and Viva Playbook', 'Board narrative, module talking points, demonstration path and defensible answers')
    heading(d, '1 Opening narrative')
    paragraph(d, f"NovaFin asked how to use ML to grow while controlling financial risk. We reviewed the supplied synthetic data, compared models with simple baselines, converted predictions into financial metrics, and applied explicit business gates. Our recommendation preserves the illustrative INR {count(board['total_crore'])} crore envelopes, with INR {count(board['automatic_risk_release_crore'])} crore automatically released to risk. Fraud supports a monitored investigation pilot and credit supports careful underwriting evaluation. Initiative, churn, equity and liquidity baselines prevent us from overstating ML value. Equity data must be reconciled, and HFT remains research only. Every decision is linked to the code, a scorecard and an assumption.")
    heading(d, '2 Corrections to explain clearly')
    for s in [
        'Say retrospective re-evaluation, not a new blind test. Training, validation and retained test roles are distinct, but earlier work already inspected the source holdouts.',
        'Say average precision when citing the imbalanced-classification score. The legacy pr_auc key is an alias and does not mean trapezoidal area.',
        'Explain why training cross-fit scores are used in cohort decision files, while the separate test metrics remain the evaluation summary.',
        'Say the actual selected calibrated credit estimator is explained through sampled interventional permutation Shapley paths. Do not describe it as a separate Random Forest explanation.',
        'Explain the one-session equity execution delay, five-session holding window, drifting portfolio weights and self-financing transaction costs.',
        'Use training mean and median baselines when discussing forecasting. Beating only persistence can be misleading.',
        'Distinguish the INR crore managerial budget from source-unit NPV, ECL and liquidity calculations. Held funds remain inside the same budget.',
        'Treat near-perfect synthetic CLV prediction, a positive HFT event proxy and pricing deviations as research observations with explicit limits.'
    ]: bullet(d, s)
    heading(d, '3 Suggested five person allocation')
    table(d, ['Speaker', 'Responsibility', 'Point to defend'], [
        ('1', 'Board question, data quality and Module 1', 'Why a prior baseline and negative expected NPV prevent automatic initiative funding.'),
        ('2', 'Credit and fraud', 'PD calibration and horizon; selected-model explanation; asymmetric investigation cost and frozen threshold.'),
        ('3', 'Customers and equity forecasting', 'Controlled CLV experiment; weak churn evidence; forecast baseline versus ranking challenger.'),
        ('4', 'Portfolios, liquidity and HFT', 'Weight drift, self-financing fees, treasury stress, proper simple baselines and execution limits.'),
        ('5', 'Derivatives and conditional capital', 'Selected pricing benchmark, Greek units, hedge sign and zero automatic release within the budget.')
    ], [0.7, 2.45, 3.81])
    heading(d, '4 Module talking points')
    for n in ORDER:
        m = mods[str(n)]; heading(d, f'Module {n} {INFO[n][0]}', 2)
        paragraph(d, interpretation(n, m))
        paragraph(d, 'Decision to state: ' + decision(n, m))
        note(d, f"Show outputs/{INFO[n][4]}; numerical source outputs/results.json → modules → {n}.")
    heading(d, '5 Board questions and answers')
    questions_all = [
        ('Did ML improve every decision', f"A strong project can reject unnecessary complexity. The validation choices are {mods['1']['selected_model']} for initiatives, {mods['5']['selected_model']} for equity, {mods['7']['selected_model']} for liquidity, and {mods['10']['selected_model']} for options. Explain each comparison before claiming that a more complex model adds value."),
        ('Is the churn model reliably worse than chance', f"The point estimate is {fmt(mods['4']['churn_test']['roc_auc'])}, but its bootstrap interval {fmt(mods['4']['churn_test_auc_interval']['lower'])} to {fmt(mods['4']['churn_test_auc_interval']['upper'])} includes 0.5 and the test contains only {count(mods['4']['churn_test']['positive_count'])} churn labels. Describe insufficient dependable evidence, not a proven inverse signal."),
        ('How does the fraud decision create value', f"At the assignment costs, the frozen rule reduces retrospective cost from INR {fmt(mods['3']['never_flag_cost_inr'], 0)} to INR {fmt(mods['3']['holdout_cost_inr'], 0)}. That supports a monitored investigation pilot. It is not yet realized profit because investigator capacity, customer friction and mature loss outcomes remain to be verified."),
        ('Are the credit recommendations automatic', 'No. The source default horizon is undefined and LGD is a collateral-recovery scenario. The output is a recommendation for manual underwriting review, not an automated approval or rejection. Customer-type diagnostics are not a complete fairness audit.'),
        ('Does the best portfolio justify releasing equity capital', 'No. Better performance within this synthetic panel does not repair inconsistent prices or establish live execution. The diversified portfolio is a research comparator, and the equity envelope remains held until source reconciliation and fresh executable validation.'),
        ('Why is the treasury forecast so simple', f"{mods['7']['selected_model']} wins validation MAE against proper baseline and ML alternatives. A complex model is not warranted merely because it beats persistence. Forecast complexity and the separate stress-buffer policy are different decisions."),
        ('Why keep HFT allocation at zero', 'Minute-resolution source timestamps cannot establish 100 ms event order or fills. An overlapping event proxy cannot be compounded into a trading return. The economic experiment may inform further research, but there is no live execution evidence.'),
        ('What is the option hedge doing', 'It offsets first-order delta under the benchmark and the assumed contract multiplier. It does not eliminate gamma, vega, rate, gap, transaction-cost or dynamic rehedging risk. Real positions and contract specifications are needed before a trade.'),
        ('How was the capital budget optimized', 'It was not statistically optimized. The original business envelopes remain a managerial scenario. Common monetary units, marginal returns and enterprise constraints are not identifiable from these files. The revision changes release gates rather than manufacturing precise optimal weights.'),
        ('What should happen after the presentation', 'Approve a conditional plan with named owners and predeclared release criteria. Verify source definitions, run prospective shadow tests and measured pilots, preserve unreleased cash inside the budget, and review observed outcomes before scaling.')
    ]
    for q, a in questions_all: heading(d, q, 2); paragraph(d, a)
    heading(d, '6 Demonstration sequence')
    for s in [
        'Open README.md and src/run_analysis.py to show the complete reproducible code entry point and module files.',
        'Open outputs/results.json to show current model winners, validation comparisons, retrospective test metrics and source fingerprints.',
        'Open the fraud test queue and threshold-cost table to connect one score, a frozen threshold, investigation status and the FN/FP cost function.',
        'Open m6_all_weights.csv and m6_daily_net_returns.csv to show signal time, delayed execution, drift and costs. Explain one holding interval instead of implying free daily rebalancing.',
        'Open m10_option_prices_greeks.csv and the pricing configuration to show selected prices, source quote flags, split provenance and the hedge sign.',
        'End with m11_board_allocation.csv: each amount, release status and reason. Check that the envelopes sum to one INR 1,000 crore budget and automatic risk release is zero.'
    ]: paragraph(d, s, style='List Number')
    heading(d, '7 Closing request')
    paragraph(d, 'Approve the conditional envelopes and the evidence needed for release. Ask the team to validate observation times, monetary units, credit horizons, operational costs and executable market data, then run prospectively measured pilots. Until the relevant gate passes, the budget remains liquid inside the same total.')
    paragraph(d, 'The detailed report develops the findings; the ten module guides provide formulas, choices, alternatives and module-specific viva answers; the code guide explains how to reproduce and inspect the evidence. Use the current figures in these generated documents and avoid quoting values from earlier versions.')
    references(d)
    path = DOCS / 'Presentation_and_Viva_Playbook.docx'; d.save(path); return path


def main():
    r = json.loads((ROOT / 'outputs' / 'results.json').read_text())
    if r['metadata'].get('project_version') != '2.0-reviewed':
        raise ValueError('Reviewed version 2 outputs are required before rebuilding documents.')
    if set(map(str, ORDER)) - set(r['modules']):
        raise ValueError('Run all analysis modules before rebuilding the documents.')
    DOCS.mkdir(parents=True, exist_ok=True); GUIDES.mkdir(parents=True, exist_ok=True)
    paths = [guide(n, r['modules'][str(n)], r['metadata']) for n in ORDER]
    paths += [report(r), code_guide(r), viva(r)]
    for path in paths:
        print(path.relative_to(ROOT))
    print(f'Built {len(paths)} reviewed Word documents from outputs/results.json.')


if __name__ == '__main__':
    main()
