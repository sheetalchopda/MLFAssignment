"""Usage (from GroupX_Code, after tools/report_assets.py and tools/allocation_evidence.py):
    python tools/build_report_v2.py  [root] [outfile]

Build Group9_Report.docx (detailed report + code guide) from verified facts/charts."""
from __future__ import annotations
import json, sys
from pathlib import Path
import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Cm, RGBColor, Emu

ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
G = ROOT
HERE = ROOT / "report_assets"; HERE.mkdir(exist_ok=True)
CH, TB = HERE / "charts", HERE / "tables"
F = json.load(open(HERE / "facts.json", encoding="utf-8"))
EV = pd.read_csv(G / "outputs" / "m9_allocation_evidence.csv")
EVS = json.load(open(G / "outputs" / "m9_allocation_evidence.json", encoding="utf-8"))
SA = json.load(open(G / "outputs" / "m5_signal_audit.json", encoding="utf-8"))   # tools/signal_audit.py
OUTFILE = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "Group9_Report.docx"

# Worked examples for the "why" explanations, read from shipped outputs (initiative 1075, loans 203941/203899, option 7001075).
import math
X1 = pd.read_csv(G / "outputs" / "m1_initiative_decisions.csv").set_index("Initiative_ID").loc[1075]
_m2 = pd.read_csv(G / "outputs" / "m2_loan_decisions.csv").set_index("Loan_ID_proxy_Customer_ID")
_ln = pd.read_csv(G / "data" / "nova_loans.csv").set_index("Customer_ID")
X2a, X2r = _m2.loc[203941], _m2.loc[203899]
cover = lambda i: _ln.loc[i, "Collateral_Value"] / _ln.loc[i, "Loan_Amount"]
X8 = pd.read_csv(G / "outputs" / "m10_option_prices_greeks.csv").set_index("Option_ID").loc[7001075]
x1_cf = [X1[f"Revenue_Year{t}"] - X1.Operating_Cost for t in (1, 2, 3)]
assert abs(-X1.Initial_Investment + sum(c / (1 + X1.Discount_Rate) ** t for t, c in enumerate(x1_cf, 1)) - X1.Base_NPV) < 1e-6
x1_be = -X1.Failure_NPV / (X1.Base_NPV - X1.Failure_NPV)
_N = lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2)))
x8_d1 = (math.log(X8.Spot / X8.Strike) + (X8.Interest_Rate + X8.Volatility ** 2 / 2) * X8.Time_to_Maturity) / (X8.Volatility * math.sqrt(X8.Time_to_Maturity))
x8_d2 = x8_d1 - X8.Volatility * math.sqrt(X8.Time_to_Maturity)
x8_put = X8.Strike * math.exp(-X8.Interest_Rate * X8.Time_to_Maturity) * _N(-x8_d2) - X8.Spot * _N(-x8_d1)
assert abs(x8_put - X8.BS_Recomputed) < 1e-6 and abs((_N(x8_d1) - 1) - X8.Delta) < 1e-6

NAVY, BLUE, INK2, MUTED = RGBColor(0x13, 0x29, 0x3D), RGBColor(0x1C, 0x5C, 0xAB), RGBColor(0x52, 0x51, 0x4E), RGBColor(0x89, 0x87, 0x81)
HEAD_FILL, ZEBRA, CALLOUT = "13293D", "F4F4F1", "EAF2FC"
BODY_FONT, HEAD_FONT = "Calibri", "Segoe UI Semibold"
GROUP = "Group 9"
TEAM = [("Sheetal Jain", "x2ssj686"), ("Ritu Agarawal", "x2ria170"), ("Vaishnavi Choppakatla", "x2vac396"), ("Swathi Gangarpu", "x2sgv203")]   # cover: name, student ID

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
for side in ("left_margin", "right_margin"): setattr(sec, side, Cm(2.0))
sec.top_margin, sec.bottom_margin = Cm(1.9), Cm(1.8)
TEXT_W = 17.0  # cm

st = doc.styles["Normal"]; st.font.name = BODY_FONT; st.font.size = Pt(10.5)
st.element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT)
st.paragraph_format.space_after = Pt(5); st.paragraph_format.line_spacing = 1.1
for lvl, size, color, before in [(1, 17, NAVY, 6), (2, 12.5, NAVY, 12), (3, 11, BLUE, 9)]:
    h = doc.styles[f"Heading {lvl}"]; h.font.name = HEAD_FONT; h.font.size = Pt(size); h.font.bold = False
    h.font.color.rgb = color; h.element.rPr.rFonts.set(qn("w:ascii"), HEAD_FONT); h.element.rPr.rFonts.set(qn("w:hAnsi"), HEAD_FONT)
    h.paragraph_format.space_before = Pt(before); h.paragraph_format.space_after = Pt(4); h.paragraph_format.keep_with_next = True
    if lvl == 1: h.paragraph_format.page_break_before = True


# ------------------------------------------------------------------ helpers
def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr(); sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), fill); tcPr.append(sh)


def cell_margins(table, top=50, bottom=50, left=80, right=80):
    tblPr = table._tbl.tblPr; m = OxmlElement("w:tblCellMar")
    for k, v in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        e = OxmlElement(f"w:{k}"); e.set(qn("w:w"), str(v)); e.set(qn("w:type"), "dxa"); m.append(e)
    tblPr.append(m)


def borders(table, color="D9D8D2", inside=True):
    tblPr = table._tbl.tblPr; b = OxmlElement("w:tblBorders")
    for edge in ("top", "bottom", "insideH") + (("left", "right", "insideV") if False else ()):
        e = OxmlElement(f"w:{edge}"); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "4"); e.set(qn("w:color"), color); b.append(e)
    for edge in ("left", "right", "insideV"):
        e = OxmlElement(f"w:{edge}"); e.set(qn("w:val"), "nil"); b.append(e)
    tblPr.append(b)


def run(p, text, bold=False, italic=False, size=None, color=None, font=None):
    r = p.add_run(text); r.bold = bold; r.italic = italic
    if size: r.font.size = Pt(size)
    if color is not None: r.font.color.rgb = color
    if font: r.font.name = font; r._element.rPr.rFonts.set(qn("w:hAnsi"), font)
    return r


def para(text="", bold_lead=None, size=None, color=None, italic=False, align=None, after=None):
    p = doc.add_paragraph()
    if bold_lead: run(p, bold_lead, bold=True, size=size, color=color)
    _rich(p, text, size=size, color=color, italic=italic)
    if align: p.alignment = align
    if after is not None: p.paragraph_format.space_after = Pt(after)
    return p


def _rich(p, text, size=None, color=None, italic=False):
    """**bold** segments inside text."""
    parts = text.split("**")
    for i, seg in enumerate(parts):
        if seg: run(p, seg, bold=(i % 2 == 1), size=size, color=color, italic=italic)


def bullets(items, size=None):
    for it in items:
        p = doc.add_paragraph(style="List Bullet"); _rich(p, it, size=size)
        p.paragraph_format.space_after = Pt(2.5)


def numbered(items):
    for it in items:
        p = doc.add_paragraph(style="List Number"); _rich(p, it); p.paragraph_format.space_after = Pt(2.5)


def table(header, rows, widths, size=9, bold_first=False, zebra=True, align_right=()):
    t = doc.add_table(rows=1 + len(rows), cols=len(header)); t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False; borders(t); cell_margins(t)
    for j, h in enumerate(header):
        c = t.rows[0].cells[j]; shade(c, HEAD_FILL); c.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        p = c.paragraphs[0]; p.paragraph_format.space_after = Pt(0); run(p, h, bold=True, size=size, color=RGBColor(255, 255, 255))
    for i, r in enumerate(rows, start=1):
        for j, v in enumerate(r):
            c = t.rows[i].cells[j]; c.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if zebra and i % 2 == 0: shade(c, ZEBRA)
            p = c.paragraphs[0]; p.paragraph_format.space_after = Pt(0); p.paragraph_format.line_spacing = 1.0
            if j in align_right: p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            _rich(p, str(v), size=size) if "**" in str(v) else run(p, str(v), size=size, bold=(bold_first and j == 0))
    for row in t.rows:
        row.cells[0]._tc.get_or_add_tcPr()
        for j, w in enumerate(widths): row.cells[j].width = Cm(w)
        trPr = row._tr.get_or_add_trPr(); cs = OxmlElement("w:cantSplit"); trPr.append(cs)
    for row in t.rows[:-1]:
        for c in row.cells:
            for q in c.paragraphs: q.paragraph_format.keep_with_next = True
    hdr = t.rows[0]._tr.get_or_add_trPr(); th = OxmlElement("w:tblHeader"); hdr.append(th)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def callout(title, text, fill=CALLOUT):
    t = doc.add_table(rows=1, cols=1); t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
    c = t.rows[0].cells[0]; c.width = Cm(TEXT_W); shade(c, fill); cell_margins(t, 110, 110, 160, 160)
    p = c.paragraphs[0]; p.paragraph_format.space_after = Pt(2); run(p, title, bold=True, color=NAVY, size=10.5)
    for line in text if isinstance(text, list) else [text]:
        q = c.add_paragraph(); q.paragraph_format.space_after = Pt(2); _rich(q, line, size=10)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def figure(name, caption, width=16.0):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(CH / f"{name}.png"), width=Cm(width)); p.paragraph_format.space_after = Pt(1)
    c = doc.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.CENTER; run(c, caption, italic=True, size=8.5, color=MUTED)


def source(text):
    p = doc.add_paragraph(); run(p, "Evidence: ", bold=True, size=8, color=MUTED); run(p, text, size=8, color=MUTED)


def code(text):
    t = doc.add_table(rows=1, cols=1); t.autofit = False; c = t.rows[0].cells[0]; c.width = Cm(TEXT_W); shade(c, "F2F2EF")
    cell_margins(t, 90, 90, 140, 140)
    lines = text.strip("\n").split("\n")
    p = c.paragraphs[0]
    for i, line in enumerate(lines):
        if i: p = c.add_paragraph()
        p.paragraph_format.space_after = Pt(0); p.paragraph_format.line_spacing = 1.0
        run(p, line if line else " ", size=8.5, font="Consolas")
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def kpis(items):
    t = doc.add_table(rows=2, cols=len(items)); t.autofit = False; t.alignment = WD_TABLE_ALIGNMENT.CENTER; cell_margins(t, 90, 60, 110, 110)
    w = TEXT_W / len(items)
    for j, (val, lab) in enumerate(items):
        a, b = t.rows[0].cells[j], t.rows[1].cells[j]; a.width = b.width = Cm(w); shade(a, CALLOUT); shade(b, CALLOUT)
        p = a.paragraphs[0]; p.paragraph_format.space_after = Pt(0); run(p, val, bold=True, size=16, color=NAVY, font=HEAD_FONT)
        q = b.paragraphs[0]; q.paragraph_format.space_after = Pt(0); run(q, lab, size=8.5, color=INK2)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def page_break(force=False):
    if force: doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def field(p, instr):
    r = p.add_run(); f1 = OxmlElement("w:fldChar"); f1.set(qn("w:fldCharType"), "begin"); r._r.append(f1)
    r2 = p.add_run(); it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = instr; r2._r.append(it)
    r3 = p.add_run(); f2 = OxmlElement("w:fldChar"); f2.set(qn("w:fldCharType"), "separate"); r3._r.append(f2)
    r4 = p.add_run("1"); r5 = p.add_run(); f3 = OxmlElement("w:fldChar"); f3.set(qn("w:fldCharType"), "end"); r5._r.append(f3)
    return r4


pct = lambda v, d=1: f"{v*100:.{d}f}%".replace("-", "−")   # true minus sign
num = lambda v, d=2, sign="": f"{v:{sign},.{d}f}".replace("-", "−")   # true minus sign
lakh = lambda v: f"₹{v:.2f} lakh" if v >= 0 else f"−₹{-v:.2f} lakh"

# ------------------------------------------------------------------ header / footer
sec.different_first_page_header_footer = True
hp = sec.header.paragraphs[0]; run(hp, "NovaFin Group Capstone  ·  ML-driven financial strategy, risk & decision support", size=8, color=MUTED)
fp = sec.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
run(fp, f"{GROUP}  ·  synthetic educational data  ·  page ", size=8, color=MUTED); r = field(fp, "PAGE"); r.font.size = Pt(8); r.font.color.rgb = MUTED

# ------------------------------------------------------------------ cover
for _ in range(3): doc.add_paragraph()
para("NOVAFIN GROUP  |  COURSE CAPSTONE", size=10, color=BLUE, after=6)
p = doc.add_paragraph(); run(p, "Machine Learning for Enterprise Financial Strategy, Risk & Capital Allocation", size=26, color=NAVY, font=HEAD_FONT)
p.paragraph_format.space_after = Pt(10)
para("Detailed report and code guide — how NovaFin should deploy ₹1,000 crore of incremental capital", size=13, color=INK2, after=24)
kpis([("₹1,000 cr", "Board capital, eight envelopes"), ("₹58.1 cr", "First-stage release, gated"), ("₹2.2 cr", "Expected loss on first stage"), ("9", "Official modules, one decision chain")])
doc.add_paragraph()
p = doc.add_paragraph(); run(p, GROUP, bold=True, size=14, color=NAVY, font=HEAD_FONT); p.paragraph_format.space_after = Pt(4)
t = table(["Team member", "Student ID"], [[n, i] for n, i in TEAM], [6.0, 3.5], size=10)
t.alignment = WD_TABLE_ALIGNMENT.LEFT
para("December 2026  ·  Version 2 (supersedes GroupX_Report_Detailed_Verified.pdf)", size=10, color=MUTED)
para("All datasets are synthetic and for educational use. Monetary dataset fields are INR lakh unless column context indicates otherwise "
     "(per-unit quote prices; loan balances); Board capital is INR crore (1 crore = 100 lakh). Random seed 42 throughout.", size=8.5, color=MUTED)
page_break(force=True)

# ------------------------------------------------------------------ contents
cp = doc.add_paragraph(); run(cp, "Contents", size=17, color=NAVY, font=HEAD_FONT)
tp = doc.add_paragraph(); field(tp, 'TOC \\o "1-2" \\h \\z \\u')
page_break()

# ================================================================== 1 EXECUTIVE SUMMARY
doc.add_heading("1. Executive summary", 1)
para("The Board asked one integrated question: **how should NovaFin use ML to grow while keeping credit, fraud, market, liquidity and "
     "derivatives risk acceptable?** We built nine modules that each run the same chain — data → ML prediction → financial metric → "
     "risk assessment → business decision — and used their outputs to size eight capital envelopes totalling ₹1,000 crore.")
callout("Our answer in three sentences", [
    "**Where:** budget ₹1,000 crore across eight envelopes — lending ₹380 cr, digital banking and fraud ₹150 cr, wealth ₹60 cr, equity ₹90 cr, "
    "liquidity reserve ₹260 cr, derivatives hedging ₹50 cr and HFT capability ₹10 cr — and release ₹58.1 cr now, where models have passed validation.",
    f"**What risk:** the first stage carries about **₹{EVS['stage_expected_loss_cr']:.1f} cr expected loss** and **₹{EVS['stage_stress_loss_cr']:.1f} cr stressed loss** "
    f"(1.3% of the budget), dominated by credit loss on approved loans and by programme spend that could fail to pay back.",
    "**How controlled:** each envelope scales only when its own financial gate is met (risk-adjusted lending margin, realised fraud savings, "
    "randomised retention uplift, prospective net Sharpe, verified HFT fills, hedge benefit against real positions).",
])
doc.add_heading("Recommended allocation", 2)
rows = []
for r in EV.itertuples():
    nm = r.Envelope.replace("HFT research and conditional trading", "HFT capability")
    rows.append([nm, f"{r.Budget_cr:,.0f}", f"{r.Stage_cap_cr:g}", r.Model_gate, f"{r.Stage_expected_loss_cr:.2f}", f"{r.Stage_stress_loss_cr:.2f}"])
rows.append(["**Total**", "**1,000**", f"**{EVS['stage_total_cr']:.1f}**", "", f"**{EVS['stage_expected_loss_cr']:.2f}**", f"**{EVS['stage_stress_loss_cr']:.2f}**"])
table(["Envelope", "Budget ₹ cr", "Stage 1 ₹ cr", "Model evidence status", "Stage-1 expected loss ₹ cr", "Stage-1 stress loss ₹ cr"], rows,
      [4.0, 1.9, 1.9, 4.2, 2.5, 2.5], align_right=(1, 2, 4, 5))
para("Stage-1 loss is an illustrative translation of each module's metric (approve-tier ECL for lending, 1/N drawdown for equity, full loss "
     "of programme spend or option premium where the benefit is unproven). Section 11 derives every figure.", size=9, color=INK2)
doc.add_heading("What the evidence says", 2)
bullets([
    f"**Credit is our strongest model.** A calibrated logistic PD model (test ROC-AUC {F['m2']['test']['roc_auc']:.3f}) is well calibrated: "
    f"Very-High-band loans have a predicted PD of {pct(F['m2']['bands']['Very High']['mean_pd'])} and an observed default rate of {pct(F['m2']['bands']['Very High']['observed'])}. "
    f"The Approve tier ({F['m2']['decisions']['Approve']['loans']:,} loans) defaults at {pct(F['m2']['decisions']['Approve']['observed'])}, versus {pct(F['m2']['default_rate'])} portfolio-wide.",
    f"**Fraud ML pays for itself.** Choosing the alert threshold by the brief's costs (₹10,000 per missed fraud, ₹500 per false alert) cuts test operational cost from "
    f"{lakh(F['m3']['cost_lakh']['Never flag'])} to {lakh(F['m3']['cost_lakh']['Random Forest + cost threshold'])} (−{pct(EVS['fraud_cost_reduction'],0)}). "
    f"Supervised detection beats Isolation Forest ({lakh(F['m3']['cost_lakh']['Isolation Forest (unsupervised)'])}).",
    f"**Equity ML does not beat simple diversification.** No return forecast passes its validation gate (rank IC > 0.03). Equal weight (1/N) earned "
    f"{pct(F['m6']['table'][0]['total_return'])} net with Sharpe {F['m6']['table'][0]['sharpe']:.2f}, ahead of Markowitz (Sharpe {F['m6']['table'][1]['sharpe']:.2f}) "
    f"and the validation-selected ML portfolio (Sharpe {F['m6']['table'][3]['sharpe']:.2f}). We recommend a 1/N core. "
    "A signal audit (six algorithms, up to 39 features) shows why ML failed: the prices behave like independent random walks, so no algorithm or feature set can fix it.",
    f"**Two targets are unpredictable and we say so.** Initiative success (AUC 0.50, the prior wins) and churn (test AUC {F['m4']['churn_test_auc']:.2f}) carry no usable signal, "
    "so those decisions rest on NPV scenarios and on CLV with a randomised experiment, not on the classifier.",
    "**Black-Scholes beats every ML pricer**, and a protective put roughly halves a −20% shock loss for a premium of about 3.7% of position value.",
    "**HFT shows a thin edge** (+2.17 bps per signal before stress, −0.35 bps under adverse costs) on minute-stamped data that cannot prove 100-millisecond fills. "
    "It gets a capability budget, not trading capital.",
])
doc.add_heading("Decisions requested from the Board", 2)
numbered([
    "Approve the eight envelopes (₹1,000 cr) as the planning budget, and the ₹58.1 cr first-stage release.",
    "Approve the stage-gate rules in Section 11: no envelope scales beyond stage 1 without its named financial evidence and independent risk sign-off.",
    "Mandate the governance controls in Section 12: model inventory, quarterly monitoring (calibration, PSI, cost per alert, tracking error), and retraining triggers.",
])
page_break()

# ================================================================== 2 FRAMEWORK
doc.add_heading("2. Decision framework, data and validation", 1)
doc.add_heading("2.1 One chain for every business", 2)
table(["Module", "ML prediction", "Financial metric", "Risk check", "Business decision"], [
    ["1 Corporate finance", "P(initiative success)", "Expected NPV = P(success) × NPV", "Adverse / optimistic scenarios", "Fund / Review / Reject"],
    ["2 Credit risk", "PD = P(default | X)", "ECL = PD × LGD × EAD", "Collateral-recovery stress", "Approve / Review / Reject"],
    ["3 Fraud", "Fraud score", "₹10,000·FN + ₹500·FP", "Cost & prevention stress", "Investigate / clear threshold"],
    ["4 Customer", "P(churn), CLV", "Value at risk = P(churn) × CLV", "Break-even uplift", "Protect / Priority / Maintain / Low-cost"],
    ["5 Equity", "Forward relative return", "Rank IC, top-minus-bottom spread", "Baseline gate", "Rank & select or fall back"],
    ["6 Portfolio", "Weights from forecasts", "Net return, Sharpe", "VaR, ES, drawdown, turnover", "Strategy choice"],
    ["7 HFT", "UP / DOWN / FLAT", "Net bps per signal", "Execution-cost stress", "Research / pilot gates"],
    ["8 Derivatives", "Option price", "Pricing error vs Black-Scholes", "Greeks, spot/vol shocks", "Pricing engine, hedge"],
    ["9 Capital", "All of the above", "Stage-1 expected/stress loss", "Gate per envelope", "₹1,000 cr allocation"],
], [2.9, 3.2, 3.9, 3.4, 3.6], size=8.5, bold_first=True)
doc.add_heading("2.2 Validation protocol (how we avoided leakage)", 2)
bullets([
    "**Model choice on validation only.** Every module splits train / validation / test (60/20/20). Models, thresholds and policies are selected on validation; test is used for reporting. "
    "Why: choosing on test would turn it into training data and overstate performance.",
    "**Time order where time exists.** Transactions use whole-date chronological splits; equities use chronological splits with label-maturity purging, walk-forward refits and a one-session execution delay; "
    "HFT uses whole trading days (12 train / 4 validation / 4 test). Why: a random split would let a model learn from the future.",
    "**Baselines must be beaten.** Training-prior classifiers, zero/mean return forecasts, median liquidity forecasts and Black-Scholes compete with every ML model. Where a baseline wins we keep it, "
    "because a model that cannot beat a simple rule adds cost and model risk for nothing.",
    "**Leaky fields removed.** Revenue projections and Expected_ROI are excluded from the M1 classifier; the offered Interest_Rate is excluded from PD (its timing is unknown); "
    "Future_Return_100ms / Future_Price_100ms are excluded from HFT features; market prices are excluded from option-pricing features.",
    "**Imbalanced-class metrics.** We report ROC-AUC, average precision, Brier score, precision, recall and F1 at the business threshold, and never rely on accuracy for fraud or churn: "
    "with 2.3% fraud, a model that never flags anything is 97.7% accurate and worthless.",
    "**Decision thresholds come from economics**, never from a default 0.5 cut (credit bands, fraud cost minimum, HFT cost hurdle), because the two kinds of error cost different amounts.",
    "**Explainability.** SHAP values are computed for the selected credit model, the fraud forest and the initiative challenger.",
    "**Honest re-use disclosure.** Test windows were examined across several iterations of this project. We therefore treat test results as retrospective evidence, not a fresh blind trial, and label best-of-test results explicitly.",
])
doc.add_heading("2.3 Data audit", 2)
table(["Dataset", "Rows", "Module", "Target", "Material data issue and treatment"], [
    ["strategic_initiatives.csv", "180", "1", "Historical_Success", "Small sample (36 validation / 36 test). Operating-cost periodicity unstated → scenario NPV."],
    ["nova_loans.csv", "5,000", "2", "Default_Flag", "No Loan_ID (Customer_ID used); default horizon unstated; Interest_Rate timing unknown → excluded."],
    ["nova_transactions.csv", "30,000", "3", "Fraud_Flag", "2.28% fraud rate; label latency unknown; time-ordered splits."],
    ["nova_customers.csv", "5,000", "4", "Churn_Flag", "1.78% churn; features carry ~no churn signal; CLV near-deterministic."],
    ["nova_market_data.csv", "21,855", "5–6", "Forward return", f"{F['m5']['ohlc_bad']:,} rows ({pct(F['m5']['ohlc_frac'],0)}) inconsistent OHLC; macro columns vary within a date → Close/Volume only."],
    ["nova_hft_orderbook.zip", "120,000", "7", "Price_Move_Class", "Timestamps at minute precision; FLAT = NO_MOVE; future-return fields excluded."],
    ["nova_options.csv", "10,000", "8", "Market_Price", f"No quote date; {F['m8']['outside_bounds']} quotes outside no-arbitrage bounds kept in evaluation."],
    ["nova_liquidity.csv", "1,216", "Suppl.", "Liquidity_Gap", "Not in the corrected brief's package; used only to size the liquidity reserve."],
], [3.6, 1.4, 1.2, 2.6, 8.2], size=8.5)
para("Customer IDs in the customer, loan and transaction files do not overlap, so integration happens at the policy level (Section 11), not by joining individual customers.", size=9, color=INK2)
page_break()

# ================================================================== 3 M1
m1 = F["m1"]
doc.add_heading("3. Module 1 — Corporate finance: which initiatives to fund", 1)
para("**Business question.** Which of 180 strategic initiatives should receive capital? **Target:** Historical_Success (76.7% successful).")
doc.add_heading("3.1 Exploratory analysis", 2)
figure("m1_eda", "Figure 3.1 — Investment distribution, growth vs ROI, and success rate by risk rating (all 180 initiatives).")
bullets([
    f"**Investment** ranges {m1['inv_min']:.0f}–{m1['inv_max']:.0f} source units (mean {m1['inv_mean']:.0f}), spread almost uniformly — there is no cluster of mega-projects.",
    f"**ROI** averages {m1['roi_mean']:.1f}% (range {m1['roi_min']:.0f}–{m1['roi_max']:.0f}%) and rises with business growth (r = {m1['growth_roi_corr']:.2f}): faster-growing units promise higher returns.",
    f"**Risk categories:** Low-risk initiatives succeeded {pct(m1['risk_success']['Low'],0)} of the time versus {pct(m1['risk_success']['Medium'],0)} (Medium) and {pct(m1['risk_success']['High'],0)} (High).",
    f"**Investment vs success:** essentially unrelated (r = {m1['inv_success_corr']:.2f}); success by investment quartile is 78% / 78% / 71% / 80%.",
])
bu = pd.read_csv(TB / "m1_bu.csv")
table(["Business unit", "Initiatives", "Mean investment", "Mean ROI", "Success rate", "Mean growth"],
      [[r.Business_Unit, int(r.n), f"{r.inv:.0f}", f"{r.roi:.1f}%", pct(r.success, 0), f"{r.growth:.1f}%"] for r in bu.itertuples()],
      [4.2, 2.2, 2.8, 2.4, 2.6, 2.8], align_right=(1, 2, 3, 4, 5))
doc.add_heading("3.2 Predicting success — model comparison", 2)
figure("m1_models", "Figure 3.2 — Validation ROC-AUC. Every candidate is at or below chance; the training prior is selected.", 13)
table(["Candidate", "Validation AUC", "Test AUC", "Test AP", "Test Brier", "Selected"], [
    ["Training prior", "0.500", "0.500", "0.750", "0.188", "Yes"], ["Engineered logistic", "0.460", "0.490", "0.752", "0.201", "No"],
    ["Shallow random forest", "0.384", "0.523", "0.818", "0.192", "No"], ["Shallow gradient boosting", "0.415", "0.543", "0.803", "0.206", "No"]],
    [4.6, 2.5, 2.2, 2.2, 2.3, 1.8], align_right=(1, 2, 3, 4))
para("With 36 validation initiatives no model separates successes from failures; the honest choice is the training prior (P = 0.78 for every initiative). "
     "At a 0.5 cut it calls every test initiative a success (accuracy 75%, recall 100%, precision 75%) — a high-looking score with zero discrimination, "
     "which is exactly why we judge classifiers by AUC and Brier rather than accuracy.")
doc.add_heading("3.3 Explainability — which characteristics are associated with success?", 2)
figure("m1_shap", "Figure 3.3 — Mean |SHAP| (log-odds) for the logistic challenger on validation + test initiatives (exact linear SHAP).", 13)
top = m1["shap_top"]
para(f"The selected prior has zero SHAP values by construction, so to answer the brief we explain the best-documented challenger (logistic regression, validation AUC "
     f"{m1['challenger_val_auc']:.2f}). Its largest attributions are **risk rating**, **business unit** and **operating cost**; larger initial investment and a higher competition index "
     "push the log-odds down. **Because this model fails validation, these are associations in a no-skill model, not reliable drivers** — the EDA finding that Low-risk projects succeed "
     "more often (89% vs ~70%) is the more trustworthy signal.")
doc.add_heading("3.4 Financial decision — expected NPV", 2)
para("For each initiative: NPV = −I₀ + Σₜ (Revenueₜ − Operating cost)/(1+r)ᵗ for t = 1…3, with r = max(7%, interest rate + 4 pp); a failed project recovers 35% salvage. "
     "**Expected NPV = P(success) × NPV(success) + (1 − P) × NPV(failure).** Adverse and optimistic scenarios move revenue ±10%, cost ±20% and r ±2 pp.")
figure("m1_npv", "Figure 3.4 — Initiatives with positive expected NPV under alternative cash-flow assumptions.", 13)
table(["Decision", "Rule", "Count"], [
    ["Fund", "A model that passes validation (AUC ≥ 0.60), positive expected and adverse-case expected NPV, P(success) ≥ 0.65, and Low/Medium risk", "0"],
    ["Review", "Positive expected NPV in the optimistic case (attractive but uncertain)", str(m1["decisions"].get("Review", 0))],
    ["Reject", "Even the optimistic case is value-destroying", str(m1["decisions"].get("Reject", 0))]], [2.2, 12.6, 2.0], align_right=(2,))
doc.add_heading("Why these assumptions and rules", 3)
table(["Assumption / rule", "Value", "Why this value"], [
    ["Discount rate", "r = max(7%, interest rate + 4 pp)", "The interest rate is what the funding costs; a strategic project is riskier than that loan, so we add a 4-point premium. "
     "The 7% floor stops a cheap quoted rate from making a risky project look valuable."],
    ["Salvage on failure", "35% of I₀, received in year 3", "A failed project rarely loses everything (assets and staff can be redeployed). 35% is an illustrative, stated assumption; more salvage softens the failure NPV."],
    ["Expected NPV", "p × NPV(success) + (1 − p) × NPV(failure)", "Plain NPV assumes the plan happens. Weighting by the success probability penalises projects whose failure loss is large."],
    ["Scenarios", "Revenue ±10%, cost ±20%, r ±2 pp", "A decision that works only in the base case is fragile: Fund needs the adverse case to stay positive; Review needs only the optimistic case."],
    ["Model gate", "Validation AUC ≥ 0.60", "AUC 0.50 is a coin flip; 0.60 demands a real margin before a model's probability may move money. The best model was the prior (0.50), so nothing is auto-funded."],
    ["Fund", "Gate, E[NPV] > 0, adverse E[NPV] > 0, P ≥ 0.65, Low/Medium risk", "Automatic funding must rest on a validated model, survive a bad scenario and carry acceptable risk; 0.65 is a governance minimum for the success probability."],
], [3.0, 4.9, 8.9], size=8.5)
para(f"**Worked example: why even an attractive project goes to Review.** Initiative 1075 ({X1.Business_Unit}, {X1.Risk_Rating} risk) invests {X1.Initial_Investment:.2f} and projects revenue of "
     f"{X1.Revenue_Year1:.2f} / {X1.Revenue_Year2:.2f} / {X1.Revenue_Year3:.2f} against operating cost of {X1.Operating_Cost:.2f} a year. With r = max(7%, {X1.Interest_Rate:.2f}% + 4 pp) = "
     f"{X1.Discount_Rate*100:.2f}%, NPV(success) = −{X1.Initial_Investment:.2f} + {x1_cf[0]:.2f}/{1+X1.Discount_Rate:.4f} + {x1_cf[1]:.2f}/{1+X1.Discount_Rate:.4f}² + "
     f"{x1_cf[2]:.2f}/{1+X1.Discount_Rate:.4f}³ = **+{X1.Base_NPV:.2f}**. If it fails it recovers 35% of the investment in year 3, so NPV(failure) = **{num(X1.Failure_NPV)}**. "
     f"With p = {X1.Predicted_Success:.4f}, expected NPV = {X1.Predicted_Success:.4f} × {X1.Base_NPV:.2f} + {1-X1.Predicted_Success:.4f} × ({num(X1.Failure_NPV)}) = **{num(X1.Expected_NPV)}**. "
     f"Breaking even needs p* = −NPV(failure) ÷ (NPV(success) − NPV(failure)) = **{x1_be*100:.1f}%**, above the {X1.Predicted_Success*100:.1f}% estimate, because a failure loses "
     f"{-X1.Failure_NPV/X1.Base_NPV:.1f} times what a success earns. The optimistic case is positive ({num(X1.Optimistic_Expected_NPV, sign="+")}) and the adverse case is not ({num(X1.Adverse_Expected_NPV)}), "
     "so it goes to Review, not Fund.", size=10)
callout("Decision and caveat", [
    "**Send the 7 Review initiatives (5 Low/Medium risk) to commercial due diligence; fund none automatically.** The result hinges on treating Operating_Cost as an annual "
    "cost over a 3-year life with no terminal value. If it is a 3-year total, 10 initiatives turn positive; with a 5-year life, 33 do. Confirming cost periodicity and project life "
    "with the business units is the single most valuable next step — it changes the answer more than any model.",
])
para("**Risks & limitations.** Tiny sample; success label definition unknown; cash flows are projections, not realised; discount rate is an assumption.", size=9.5)
source("outputs/m1_initiative_decisions.csv, Research_Extensions/Calculated_Risk_Modules_1_4_8/outputs/m1_model_comparison.csv, m1_scenario_comparison.csv; src/classification_modules.py::module1.")
page_break()

# ================================================================== 4 M2
m2 = F["m2"]
doc.add_heading("4. Module 2 — Credit risk: PD, expected credit loss, approve/review/reject", 1)
para(f"**Business question.** Grow lending while containing defaults. 5,000 loans (corporate and retail); default rate {pct(m2['default_rate'])}.")
doc.add_heading("4.1 PD model comparison", 2)
table(["Candidate", "Validation AUC", "Validation Brier", "Test AUC", "Test AP", "Test Brier"], [
    ["Calibrated logistic (selected)", "0.731", "0.1427", "0.755", "0.446", "0.1363"], ["Engineered calibrated logistic", "0.729", "0.1428", "0.748", "0.444", "0.1368"],
    ["Engineered calibrated boosting", "0.698", "0.1472", "0.729", "0.404", "0.1417"]], [5.2, 2.4, 2.5, 2.1, 2.1, 2.2], align_right=(1, 2, 3, 4, 5))
para("The model is selected by **validation Brier score** because its probability feeds the ECL formula — calibration matters more than ranking alone. "
     "Earlier iterations also compared training-prior, uncalibrated logistic and random forest. We deliberately avoid class re-weighting, which would inflate PDs.")
figure("m2_shap_bands", "Figure 4.1 — Left: mean |SHAP| of the selected model (probability scale, 60 test loans, permutation SHAP). Right: predicted vs observed default by band.")
para("**Explainability.** Loan amount, credit score, debt-to-income, income and past default drive predicted PD — the classic affordability and track-record variables a credit officer would expect.")
doc.add_heading("4.2 PD output and risk bands", 2)
para("Every borrower receives Loan_ID (Customer_ID proxy), Predicted_PD and Risk_Category (file: outputs/m2_loan_decisions.csv). We kept the brief's illustrative cut-offs "
     "because the observed default rate in each band is within 2.5 points of the predicted PD, so each band means what its label says.")
b = m2["bands"]
table(["Band (PD)", "Loans", "Mean predicted PD", "Observed default", "ECL / EAD"],
      [[f"{k} ({c})", f"{v['loans']:,}", pct(v["mean_pd"]), pct(v["observed"]), pct(v["ecl_rate"])] for (k, v), c in zip(b.items(), ["<5%", "5–15%", "15–30%", ">30%"])],
      [4.2, 2.4, 3.4, 3.2, 3.0], align_right=(1, 2, 3, 4))
doc.add_heading("4.3 Expected credit loss and the lending decision", 2)
para("ECL = PD × LGD × EAD with EAD = Loan_Amount and LGD = clip(1 − 70% × collateral / EAD, 10%, 90%) — a collateral-aware refinement of the brief's flat 40%. "
     f"Portfolio ECL is {pct(m2['ecl_rate'],2)} of EAD; if collateral realises only 50%, it rises to {pct(m2['ecl_sens'][0]['ecl_over_ead'],2)}.")
d = m2["decisions"]
table(["Decision", "Rule", "Loans", "Mean PD", "Observed default", "ECL / EAD"], [
    ["Approve", "PD < 12%, ECL/EAD < 7%, collateral ≥ 40% of EAD", f"{d['Approve']['loans']:,}", pct(d["Approve"]["mean_pd"]), pct(d["Approve"]["observed"]), pct(d["Approve"]["ecl_rate"])],
    ["Review", "Everything between — manual underwriting", f"{d['Review']['loans']:,}", pct(d["Review"]["mean_pd"]), pct(d["Review"]["observed"]), pct(d["Review"]["ecl_rate"])],
    ["Reject", "PD ≥ 30% or ECL/EAD ≥ 18%", f"{d['Reject']['loans']:,}", pct(d["Reject"]["mean_pd"]), pct(d["Reject"]["observed"]), pct(d["Reject"]["ecl_rate"])]],
    [2.0, 6.0, 1.8, 2.2, 2.6, 2.2], align_right=(2, 3, 4, 5))
para("**Terms.** PD (probability of default) is the chance the borrower fails to repay. EAD (exposure at default) is what is owed when that happens, here the loan amount. "
     "LGD (loss given default) is the share of EAD lost after selling the collateral. ECL (expected credit loss) = PD × LGD × EAD is the average loss to provision and price for.", size=10)
doc.add_heading("Why these thresholds", 3)
table(["Rule", "Value", "Why this value"], [
    ["LGD", "clip(1 − 70% × collateral ÷ EAD, 10%, 90%)", "Uses each loan's collateral instead of the brief's flat 40%. Forced sales realise less than book value (70% base, 50% stress). "
     "The 10% floor and 90% cap are stated assumptions: recovery always costs something, and unsecured loans usually recover something."],
    ["Model selection", "Lowest validation Brier score", "ECL multiplies the PD, so the probability level must be right, not only the ranking. Class re-weighting is avoided because it inflates PDs."],
    ["Risk bands", "5% / 15% / 30%", "The brief's illustrative bands, kept because the observed default rate is within 2.5 pp of the predicted PD in every band."],
    ["Approve: PD", "< 12%", f"Well below the {pct(m2['default_rate'])} book default rate; the approve tier actually defaulted at {pct(d['Approve']['observed'])}."],
    ["Approve: ECL/EAD", "< 7%", "Expected loss must fit inside the ~8% net margin assumed in Section 4.4; above that the average loan loses money."],
    ["Approve: collateral", "≥ 40% of EAD", "Guarantees a real recovery: LGD can then be at most 1 − 0.7 × 0.4 = 72%."],
    ["Reject", "PD ≥ 30% or ECL/EAD ≥ 18%", f"30% starts the Very High band, where {pct(b['Very High']['observed'],0)} actually defaulted. An 18% expected loss exceeds any plausible lending margin, whatever the PD."],
    ["Review", "Everything in between", "The model informs; a human underwriter decides the uncertain middle."],
], [3.0, 4.6, 9.2], size=8.5)
para(f"**Worked examples.** Loan 203941 ({X2a.Customer_Type.lower()}): EAD = {X2a.EAD:,.0f}, collateral = {cover(203941)*100:.0f}% of EAD, so LGD = 1 − 0.7 × {cover(203941):.3f} = {X2a.LGD*100:.1f}%. "
     f"With PD = {X2a.Predicted_PD*100:.1f}%, ECL = {X2a.Predicted_PD*100:.2f}% × {X2a.LGD*100:.2f}% × {X2a.EAD:,.0f} ≈ **{X2a.ECL:,.0f}, or {X2a.ECL_pct_EAD*100:.1f}% of EAD**. It passes all three approve "
     f"tests (PD < 12%, ECL/EAD < 7%, collateral ≥ 40%), so it is approved; with the brief's flat 40% LGD its ECL would be {X2a.Predicted_PD*0.40*X2a.EAD:,.0f}. "
     f"Loan 203899 shows **why PD has its own limit**: its collateral is {cover(203899)*100:.0f}% of the loan, so LGD hits the 10% floor and ECL/EAD is only {X2r.ECL_pct_EAD*100:.1f}%, "
     f"but PD is {X2r.Predicted_PD*100:.1f}%, so it is rejected. Collateral reduces the loss if default happens; it does not make default less likely.", size=10)
doc.add_heading("4.4 Can we lend more? Controlled expansion", 2)
table(["Policy (test cohort)", "Eligible loans", "Observed default", "Stressed ECL / EAD"],
      [[p_[0], f"{int(p_[1])}", pct(p_[2]), pct(p_[3])] for p_ in m2["policy"]], [6.4, 3.2, 3.4, 3.8], align_right=(1, 2, 3))
para("Extending eligibility to PD ≤ 15% adds 88 test borrowers, of whom 14 defaulted (15.9%) — far riskier than the existing approvals. "
     "Illustrative unit economics for a 100-lakh loan with 8-lakh net margin, 1-lakh origination cost and 12% discount: NPV = −1 + (8 − PD × LGD × 100)/1.12, "
     "which is **+0.79 lakh at PD 15% / LGD 40% but −2.79 lakh at PD 20% / LGD 50%**. Expansion is viable only with verified margins.")
callout("Decision", f"Use the calibrated logistic PD in a **conditional underwriting pilot**: auto-approve tier as defined, manual review for the middle band, "
        f"reject PD ≥ 30% or ECL/EAD ≥ 18%. First stage ₹20 cr corporate + ₹15 cr retail; on approve-tier ECL/EAD of ~2.1–2.2% this carries ≈₹0.75 cr expected and ≈₹1.17 cr stressed loss.")
para("**Risks & limitations.** Default horizon undefined (PD is not a 12-month PD); EAD = original amount; fairness by protected characteristics not testable; the brief's money units "
     "are ambiguous for this file, so we report ECL as a rate of EAD.", size=9.5)
source("outputs/m2_loan_decisions.csv, m2_shap_importance.csv, m2_ecl_sensitivity.csv; Calculated_Risk_Modules_1_4_8/outputs/m2_model_comparison.csv, m2_policy_comparison.csv, m2_incremental_risk.csv.")
page_break()

# ================================================================== 5 M3
m3 = F["m3"]
doc.add_heading("5. Module 3 — Fraud detection: cost-optimal alerts", 1)
para(f"**Business question.** Catch fraud without flooding investigators. 30,000 transactions, {m3['frauds']} frauds ({pct(m3['fraud_rate'],2)}).")
doc.add_heading("5.1 Exploratory analysis", 2)
figure("m3_eda", "Figure 5.1 — Fraud rate by transaction type, location, amount relative to the customer's average, and account age. Dashed line = overall rate.")
e = m3["eda"]
bullets([
    f"**Behaviour dominates:** transactions above 5× the customer's average amount are fraudulent {pct(e['Amount vs customer average']['>5×'])} of the time — about 4× the base rate; at or below the average the rate is {pct(e['Amount vs customer average']['≤1×'])}.",
    f"**Type:** transfers are riskiest ({pct(e['Transaction_Type']['Transfer'])}) versus payments ({pct(e['Transaction_Type']['Payment'])}).",
    f"**Account age:** new accounts (≤6 months) run at {pct(e['Account age']['≤6m'])}. **Location and merchant** differ little (2.1–2.5%).",
])
doc.add_heading("5.2 Supervised models and the cost-based threshold", 2)
table(["Model", "Validation AUC", "Test AUC", "Test AP", "Role"], [
    ["Random forest (calibrated) — core", f"{m3['auc']['ExistingRF_validation'][0]:.3f}", f"{m3['auc']['ExistingRF_test'][0]:.3f}", f"{m3['auc']['ExistingRF_test'][1]:.3f}", "Selected in core run (min validation cost)"],
    ["Gradient boosting (calibrated)", f"{m3['auc']['Boost_validation'][0]:.3f}", f"{m3['auc']['Boost_test'][0]:.3f}", f"{m3['auc']['Boost_test'][1]:.3f}", "Challenger"],
    ["XGBoost (calibrated)", f"{m3['auc']['XGBoost_validation'][0]:.3f}", f"{m3['auc']['XGBoost_test'][0]:.3f}", f"{m3['auc']['XGBoost_test'][1]:.3f}", "Selected in extension (validation cost ₹8.86 lakh)"],
    ["Isolation Forest (unsupervised)", "—", f"{m3['iso']['roc_auc']:.3f}", f"{m3['iso']['ap']:.3f}", "Anomaly benchmark"]],
    [5.4, 2.3, 1.9, 1.9, 5.3], align_right=(1, 2, 3))
figure("m3_threshold", "Figure 5.2 — Validation cost across thresholds; the minimum, not 0.5, sets the alert rule.", 13)
rf = m3["rf"]; xg = m3["xgb"]
para(f"Expected operational cost = ₹10,000 × missed frauds + ₹500 × false alerts. Scanning every threshold on validation gives **{rf['threshold']:.3f}** for the forest. "
     f"Because fraud is rare and a miss costs 20× an investigation, the optimum flags anything with even a ~4% fraud score. On test it raises {rf['alerts']} alerts and catches "
     f"{rf['confusion']['tp']} of 143 frauds (precision {pct(rf['precision'])}, recall {pct(rf['recall'])}, F1 {rf['f1']:.2f}). XGBoost at {xg['threshold']:.3f} raises {xg['alerts']} alerts "
     f"(precision {pct(xg['precision'])}, recall {pct(xg['recall'])}) at an almost identical cost.")
callout("Why the threshold is so low, and why we choose by cost", [
    "**Break-even probability.** Investigating a transaction costs ₹500 whether or not it is fraud; letting it through costs ₹10,000 × p on average. Investigating is cheaper whenever "
    "10,000 × p > 500 × (1 − p), that is p > 500 ÷ 10,500 = **4.76%**. The validation scan, which uses the actual scores, lands close to this break-even "
    f"({rf['threshold']:.3f} forest, {xg['threshold']:.3f} XGBoost). A 0.5 cut-off ignores the 20:1 cost ratio and would catch almost no fraud.",
    "**Why calibrate the scores:** the rule compares a score with a probability (4.76%), so scores must behave like probabilities. "
    "**Why choose the model by cost, not AUC:** cost is the brief's objective, and the highest-AUC model need not be cheapest at its best threshold. "
    "**Why the extension's XGBoost policy also caps alerts at 10% of validation transactions:** investigators are finite, and a threshold that floods the queue cannot be run.",
])
doc.add_heading("5.3 Supervised vs anomaly detection", 2)
figure("m3_cost", "Figure 5.3 — Test operational cost under the brief's assumptions (5,981 transactions, 143 frauds).", 13)
iso = m3["iso"]
table(["Approach", "Alerts", "Frauds caught", "False alerts", "Test cost", "Saving vs never flag"], [
    ["Never flag", "0", "0", "0", lakh(14.30), "—"],
    ["Flag everything", "5,981", "143", "5,838", lakh(m3["flag_all_lakh"]), lakh(14.30 - m3["flag_all_lakh"])],
    ["Isolation Forest (same alert budget)", f"{iso['test_alerts']}", f"{iso['confusion']['tp']}", f"{iso['confusion']['fp']}", lakh(m3["cost_lakh"]["Isolation Forest (unsupervised)"]), lakh(14.30 - m3["cost_lakh"]["Isolation Forest (unsupervised)"])],
    ["Random forest + cost threshold", f"{rf['alerts']}", f"{rf['confusion']['tp']}", f"{rf['confusion']['fp']}", lakh(m3["cost_lakh"]["Random Forest + cost threshold"]), lakh(14.30 - m3["cost_lakh"]["Random Forest + cost threshold"])],
    ["XGBoost + cost threshold", f"{xg['alerts']}", f"{xg['tp']}", f"{xg['fp']}", lakh(m3["cost_lakh"]["XGBoost + cost threshold"]), lakh(14.30 - m3["cost_lakh"]["XGBoost + cost threshold"])]],
    [5.2, 1.6, 2.2, 2.0, 2.6, 3.2], align_right=(1, 2, 3, 4, 5))
para("Isolation Forest finds unusual transactions without labels, but unusual is not the same as fraudulent: with the same alert budget it catches 46 frauds versus 70 for the supervised model. "
     "It remains useful as a second-line monitor for **new fraud patterns** that have no labels yet.")
figure("m3_shap", "Figure 5.4 — Mean |SHAP| of the supervised forest on 600 test transactions (TreeExplainer).", 13)
para("**Explainability** confirms the EDA: the amount and the amount relative to the customer's history dominate, followed by location and merchant category.")
callout("Decision", "Deploy the cost-thresholded supervised model as a **monitored investigation queue** (no automatic blocking). It cuts fraud-related operational cost by about one third "
        f"versus no alerts. Keep Isolation Forest as an unlabelled-pattern monitor. First stage ₹5 cr of the ₹150 cr digital envelope, scaled on realised savings and investigator capacity. "
        f"**Why no automatic blocking:** about {pct(1 - rf['precision'], 0)} of alerts are genuine customers (precision {pct(rf['precision'], 0)}), and the cost of blocking them is not in the brief's formula.")
para("**Risks & limitations.** Labels may mature late; prevention is assumed 100% at alert (a 75% planning case lowers savings to ₹2.77 lakh per batch); customer friction is not costed; "
     "annual transaction volume is unknown, so we quote savings per test batch.", size=9.5)
source("outputs/results.json modules.3, m3_*_threshold_costs.csv, m3_eda_*.csv; Calculated_Risk_Modules_1_4_8/outputs/m3_model_comparison.csv, m3_policy_stress.csv.")
page_break()

# ================================================================== 6 M4
m4 = F["m4"]
doc.add_heading("6. Module 4 — Customer analytics: churn, CLV and who to contact", 1)
para(f"**Business question.** Which customers should relationship managers prioritise? 5,000 customers; churn rate {pct(m4['churn_rate'],2)} (89 churners).")
doc.add_heading("6.1 Churn prediction", 2)
table(["Candidate", "Validation AUC", "Validation AP", "Test AUC", "Test AP"], [
    ["Logistic (selected on validation AP)", "0.576", "0.036", "0.415", "0.016"], ["Training prior", "0.500", "0.018", "0.500", "0.018"],
    ["Class-weighted logistic", "0.566", "0.031", "0.433", "0.041"], ["Gradient boosting", "0.502", "0.020", "0.504", "0.019"]],
    [6.2, 2.6, 2.6, 2.4, 2.4], align_right=(1, 2, 3, 4))
para("Churn is not predictable from these features: test AUC is below 0.5 and only 18 test customers churned. At a 0.5 cut the model predicts nobody churns — 98.2% accuracy, "
     "0% recall — the textbook case of misleading accuracy. Our deployment gate (validation AUC ≥ 0.60 and AP ≥ 1.2× prevalence) **fails**, so churn scores are not used for targeting. "
     f"**Why these gate values:** a random score has AUC 0.50 and an AP equal to the churn rate ({pct(m4['churn_rate'],1)}), so the gate asks for a clear margin over chance on both "
     "measures (at least 20% better than random at finding churners) before churn scores may steer money.")
doc.add_heading("6.2 Customer lifetime value", 2)
cv = m4["clv_val"]
table(["CLV model", "Validation MAE", "Validation R²"], [["Ridge regression (selected)", f"{cv['Ridge']['mae']:,.0f}", f"{cv['Ridge']['r2']:.4f}"],
      ["Random forest", f"{cv['RandomForest']['mae']:,.0f}", f"{cv['RandomForest']['r2']:.4f}"], ["Training median", f"{cv['TrainMedian']['mae']:,.0f}", f"{cv['TrainMedian']['r2']:.3f}"]],
      [6.2, 4.4, 4.4], align_right=(1, 2))
para(f"CLV is almost an exact linear function of the customer's financial variables (test R² {m4['clv_r2']:.4f}, MAE {m4['clv_mae']:.0f}). It is reliable for ranking value, "
     "although its horizon and margin basis are not documented.")
doc.add_heading("6.3 Prioritisation and the 1,000-customer answer", 2)
figure("m4_segments", "Figure 6.1 — 2×2 segmentation at the medians of predicted churn and CLV; blue = the 1,000 customers to contact.", 14)
sg = m4["segments"]
table(["Segment", "Rule", "Customers", "Mean churn score", "Mean CLV", "In top 1,000", "Action"], [
    ["Protect", "High CLV, low churn", f"{sg['Protect']['customers']:,}", pct(sg["Protect"]["mean_churn"], 2), f"{sg['Protect']['mean_clv']:,.0f}", f"{sg['Protect']['top1000']:.0f}", "Relationship upkeep"],
    ["Priority retention", "High CLV, high churn", f"{sg['Priority retention']['customers']:,}", pct(sg["Priority retention"]["mean_churn"], 2), f"{sg['Priority retention']['mean_clv']:,.0f}", f"{sg['Priority retention']['top1000']:.0f}", "RM outreach"],
    ["Maintain", "Low CLV, low churn", f"{sg['Maintain']['customers']:,}", pct(sg["Maintain"]["mean_churn"], 2), f"{sg['Maintain']['mean_clv']:,.0f}", "0", "Digital service"],
    ["Low-cost intervention", "Low CLV, high churn", f"{sg['Low-cost intervention']['customers']:,}", pct(sg["Low-cost intervention"]["mean_churn"], 2), f"{sg['Low-cost intervention']['mean_clv']:,.0f}", "0", "Automated offers"]],
    [3.2, 3.1, 1.9, 2.3, 2.0, 1.9, 2.6], size=8.5, align_right=(2, 3, 4, 5))
bullets([
    "**Why medians for the 2×2:** they split customers into four groups of similar size without tuning the cut-offs on outcomes.",
    f"**Why rank by CLV, not P(churn) × CLV:** with no churn signal, multiplying by P(churn) only adds noise to the one quantity we can predict (CLV, R² {m4['clv_r2']:.4f}).",
    "**Why randomise:** a customer who stays after a call may have stayed anyway. Only a hold-out group that gets no offer measures the uplift the call causes.",
    "**Break-even uplift.** Contacting a customer costs 0.5% of CLV; keeping them is worth 50% of CLV (the realisable margin), received a year later and discounted at 12%. "
    "A campaign that cuts churn by Δ is worth Δ × 0.5 × CLV ÷ 1.12 − 0.005 × CLV per customer, which is zero at Δ = 0.005 × 1.12 ÷ 0.5 = **1.12 percentage points**. "
    "Below that the calls cost more than they save.",
])
callout("If NovaFin can contact only 1,000 customers", [
    f"**Contact the 1,000 customers with the highest predicted CLV** ({sg['Priority retention']['top1000']:.0f} Priority-retention, {sg['Protect']['top1000']:.0f} Protect). "
    f"They hold **{pct(m4['top_share_clv'],0)} of total predicted CLV** (mean CLV {m4['top_mean_clv']:,.0f} vs {m4['all_mean_clv']:,.0f} overall); the full list is outputs/m4_customer_retention_rank.csv.",
    "Because churn cannot be predicted, rank by value, not by P(churn) × CLV. **Randomise**: offer to half, hold out half, and measure retained margin. With contact cost at 0.5% of CLV "
    "and 50% of retained CLV realisable, the campaign breaks even at about 1.1 percentage points of churn reduction (1.0 pp undiscounted).",
])
para("**Risks & limitations.** No uplift data; churn label window unknown; CLV basis undocumented; customer IDs do not link to loans/transactions. Budget: ₹0.1 cr experiment from the ₹60 cr wealth envelope.", size=9.5)
source("outputs/m4_customer_retention_rank.csv, m4_clv_test_predictions.csv, results.json modules.4; Calculated_Risk_Modules_1_4_8/outputs/m4_*.csv.")
page_break()

# ================================================================== 7 M5
m5 = F["m5"]
doc.add_heading("7. Module 5 — Equity markets: can ML pick winning stocks?", 1)
para("**Business question.** Can ML identify stocks with superior future returns? 15 stocks, 1,457 trading days.")
doc.add_heading("7.1 Data quality and leakage controls", 2)
bullets([f"{m5['ohlc_bad']:,} rows ({pct(m5['ohlc_frac'],0)}) have impossible OHLC (e.g. Close above High) and macro columns take 15 different values on the same date — so only Close, Volume, Ticker and Sector are used.",
         "Features are known at the close of day t; trades execute at the close of t+1; labels that overlap the split are purged; models are refitted walk-forward on matured labels only."])
doc.add_heading("7.2 Return models (core pipeline, 5-day horizon)", 2)
cm, cvl = m5["core"], m5["core_val"]
table(["Model", "Validation MAE", "Validation rank IC", "Test MAE", "Test rank IC", "Test R²"], [
    ["Training-mean baseline (selected)", f"{cvl['Training-mean baseline']['mae']*100:.3f}%", "—", f"{cm['Training-mean baseline']['mae']*100:.3f}%", "—", f"{cm['Training-mean baseline']['r2']:.4f}"],
    ["Zero-return baseline", f"{cvl['Zero-return baseline']['mae']*100:.3f}%", "—", f"{cm['Zero-return baseline']['mae']*100:.3f}%", "—", f"{cm['Zero-return baseline']['r2']:.4f}"],
    ["Ridge", f"{cvl['Ridge']['mae']*100:.3f}%", f"{cvl['Ridge']['rank_ic']:.3f}", f"{cm['Ridge']['mae']*100:.3f}%", f"{cm['Ridge']['rank_ic']:.3f}", f"{cm['Ridge']['r2']:.4f}"],
    ["Random forest", f"{cvl['RandomForest']['mae']*100:.3f}%", f"{cvl['RandomForest']['rank_ic']:.3f}", f"{cm['RandomForest']['mae']*100:.3f}%", f"{cm['RandomForest']['rank_ic']:.3f}", f"{cm['RandomForest']['r2']:.4f}"]],
    [5.0, 2.4, 2.6, 2.2, 2.4, 2.2], align_right=(1, 2, 3, 4, 5))
doc.add_heading("7.3 Extended search: 5, 10 and 20-day horizons", 2)
figure("m5_ic", "Figure 7.1 — Mean daily rank IC by horizon. Validation signals do not persist into test; none clears the 0.03 gate.", 14)
para("We tested 46 engineered price/volume features plus 20 regime interactions, Ridge, ElasticNet, random forest and boosting, cross-sectional ranks, PCA and moving-average challengers. "
     "**No model ranks stocks better than chance out of sample** (all test ICs within ±0.02) and every model's MAE is 0.8–2.3% worse than the constant mean.")
callout("Why we judge return models this way", [
    "**Rank IC, not R².** A stock-selection strategy needs the order right: buy the stocks expected to do best. Rank IC is the Spearman correlation between predicted and realised ranks "
    "across the 15 stocks on each date (+1 perfect, 0 no skill). R² is close to zero for every return model, which is normal for stock returns and says little about ranking.",
    "**Gate at IC > 0.03 and MAE no worse than the mean.** 0.03 is a conventional floor for a usable ranking signal; weaker signals rarely survive trading costs. A forecast with higher error "
    "than 'predict the average' adds error, not information.",
    "**Leakage controls.** Features are known at the close of day t and trades happen at the close of t+1, because nobody can trade at the price that created the signal. Labels span several days, "
    "so overlapping labels are purged at each split. Every rebalance pays 10 bps per unit traded, so high-turnover strategies are not flattered.",
])
doc.add_heading("7.4 Stock ranking strategy", 2)
para(f"At each of 58 five-day rebalances we predicted returns, ranked the 15 stocks and bought the top 5. Net of 10 bps costs the top-5 portfolio returned "
     f"**{pct(m5['top5_net'])}**, versus **{pct(m5['eq_net'])}** for holding all 15 equally. Concentrating on the model's picks destroyed value.")

# ---- 7.5 signal audit (tools/signal_audit.py -> outputs/m5_signal_audit.json)
sa_a, sa_s, sa_r, sa_w = SA["data_checks"], SA["statistics"], SA["robustness"], SA["window"]
sag = pd.DataFrame(SA["models"]); bl = SA["best_looking"]
ir = lambda model, small: sag[(sag.model == model) & (sag.feature_set.str.contains("submitted") == small)].iloc[0]
n_big = int(sag.n_features.max()); seed_t = pd.Series([s["t_stat"] for s in sa_r["seeds"]])
inside = int((sag.oos_ic.abs() < sa_s["noise_band_2se"]).sum())
doc.add_heading("7.5 Would a different algorithm or more features help? A signal audit", 2)
para("The natural response to a failed model is a stronger algorithm or more features, so we tested both. To keep the test window blind, the audit uses only the "
     f"training and validation period (feature dates {sa_w['first_feature_date']} to {sa_w['last_feature_date']}). tools/signal_audit.py reproduces every number below.")
para("**First, the data itself.** These checks need no model. They show that the prices behave like independent random walks.")
lo_ac, hi_ac = sa_a["autocorr_lags_1_10_range"]
table(["Check", "Result", "What it means"], [
    ["Does a stock's past return predict its next one? (autocorrelation, lags 1–10)", f"Between {lo_ac:+.3f} and {hi_ac:+.3f}; noise band ±{sa_a['autocorr_noise_band_95']:.3f}", "No momentum or reversal to learn"],
    ["Do returns trend or revert over 5–20 days? (variance ratio)", f"{sa_a['variance_ratio_5']:.2f} (5-day) and {sa_a['variance_ratio_20']:.2f} (20-day)", "Exactly what a random walk gives (1.00)"],
    ["Do stocks move together?", f"Average pairwise correlation {sa_a['avg_pairwise_corr']:.3f}; same sector {sa_a['same_sector_corr']:.3f}", "Real equities are typically 0.2–0.5. There is no market or sector factor to exploit"],
    ["Do the market-wide columns carry information?", f"{max(sa_a['macro_distinct_values_per_date_median'].values())} different values on each date; |correlation| with next-day return ≤ "
     f"{max(abs(v) for v in sa_a['macro_corr_next_day_return'].values()):.3f}", "Each row has its own random draw, not a real market feed"]],
    [5.0, 5.6, 6.2], size=8.5)
para(f"**Second, six algorithms × two feature sets.** We added {n_big - 3} engineered features to the 3 the pipeline uses: lagged returns, 5–120-day momentum, volatility regimes, RSI, "
     "moving-average gaps, distance from recent highs and lows, volume shocks, skewness, and peer- and sector-relative versions. Ridge, logistic regression, k-nearest neighbours, random forest, "
     f"gradient boosting and a neural network were each run through purged walk-forward validation ({sa_w['walk_forward']}) and scored on "
     f"{sa_s['independent_periods']} non-overlapping 6-day periods.")
figure("m5_signal_audit", "Figure 7.2 — Rank IC on the data each model was fitted to (grey) and on unseen walk-forward periods (blue). The shaded band is ±2 standard errors "
       "around zero; results inside it are indistinguishable from luck.", 15.5)
para(f"More features and more flexible models raised the fit on training data (random forest from {ir('Random forest', True).in_sample_ic:.2f} to "
     f"{ir('Random forest', False).in_sample_ic:.2f}), while the score on unseen data stayed near zero. The models memorised noise; they did not find signal. "
     f"{inside} of {len(sag)} combinations sit inside the luck band.")
para(f"**Third, the one apparent success.** The neural network on {n_big} features scored IC {bl['oos_ic']:+.3f} (t = {bl['t_stat']:.2f}). With {sa_s['combinations_tested']} combinations, "
     f"the chance that at least one reaches |t| > 2 by luck alone is about {sa_s['prob_at_least_one_abs_t_above_2_by_luck']*100:.0f}% (treating them as independent), so we re-tested it.")
table(["Re-test of the neural network", "Result", "Verdict"], [
    ["Original run (seed 42)", f"IC {bl['oos_ic']:+.3f}, t = {bl['t_stat']:.2f}", "Looks significant"],
    ["Same model, 10 other random seeds", f"Mean IC {sa_r['seed_mean_ic']:+.3f}; t from {sa_r['seed_t_range'][0]:+.2f} to {sa_r['seed_t_range'][1]:+.2f}; "
     f"{sa_r['seeds_t_above_2']} of 10 above 2", "The result depends on the seed, not the data"],
    ["Same model, 4 other time splits", f"t from {sa_r['split_t_range'][0]:+.2f} to {sa_r['split_t_range'][1]:+.2f}", "Not significant in any"],
    ["Placebo: future returns shuffled across stocks (no signal by construction), 20 runs", f"t spread (s.d.) {sa_r['placebo_t_sd']:.2f}; "
     f"{sa_r['placebo_share_abs_t_above_2']*100:.0f}% beyond ±2", f"The seed re-runs vary just as much (s.d. {seed_t.std(ddof=0):.2f}), so the result is luck"]],
    [5.4, 5.8, 5.6], size=8.5)
para("**What would actually help is different information, not a different algorithm:** company fundamentals and earnings revisions, a universe of hundreds of stocks, "
     "a longer history and a genuine market feed. None of these is in the dataset, and we will not invent them. Even then, statistical power is tight: with 15 stocks over 5.5 years "
     f"a model needs a true IC of about {sa_s['min_detectable_ic_full_history_80pct_power']:.2f} to be detected reliably (80% power), and practitioners already regard an IC of 0.05 as a good signal.")
callout("Decision", "ML stock selection is **not** approved for capital. Do not keep changing algorithms or features on this data: Section 7.5 shows there is no signal to find, and "
        "searching until something works would repeat the best-of-test trap described in Section 8.1. Keep the forecasting pipeline as a research challenger and re-test only on new, clean price data "
        "(verified OHLC, consistent macro feed).")
source("outputs/results.json modules.5, m5_rebalance_rankings.csv, m5_signal_audit.json and .csv (tools/signal_audit.py); "
       "Market_Forecasting_and_Portfolio/outputs/forecast_horizons.csv, daily_rank_ic.csv.")
page_break()

# ================================================================== 8 M6
t6 = F["m6"]["table"]
doc.add_heading("8. Module 6 — Portfolio optimisation and backtest", 1)
para("**Business question.** Turn predictions into a portfolio and compare **equal weight, traditional Markowitz and ML-predicted-return** portfolios on the same 290-session test window, net of 10 bps per unit traded.")
table(["Strategy", "Net total return", "Ann. volatility", "Sharpe", "Max drawdown", "Daily VaR 95%", "Daily ES 95%"],
      [[r["strategy"], pct(r["total_return"]), pct(r["ann_vol"]), f"{r['sharpe']:.2f}", pct(r["max_dd"]), pct(r["var95"], 2), pct(r["es95"], 2)] for r in t6],
      [5.6, 1.9, 1.9, 1.4, 2.0, 2.0, 2.0], size=8.5, align_right=(1, 2, 3, 4, 5, 6))
figure("m6_curves", "Figure 8.1 — Cumulative net return. The dashed line is the best of 23 variants on test and was chosen after seeing test results.", 15)
figure("m6_sharpe", "Figure 8.2 — Risk-adjusted return on the test window.", 12.5)
doc.add_heading("How the measures are defined, and why we use them", 3)
table(["Measure / rule", "Definition", "Why we use it"], [
    ["Sharpe ratio", "mean(daily net return) ÷ s.d.(daily net return) × √252", f"Return per unit of risk, so strategies with different risk can be compared. Because it uses daily returns, 1/N scores "
     f"{t6[0]['sharpe']:.2f}, not annual return ÷ annual volatility ({pct(t6[0]['ann_return'])} ÷ {pct(t6[0]['ann_vol'])} = {t6[0]['ann_return']/t6[0]['ann_vol']:.2f})."],
    ["Annualised volatility", "s.d.(daily return) × √252", "The typical size of a year's swings."],
    ["Maximum drawdown", "Worst fall from a previous peak", "The loss an investor actually lives through; Section 11 uses it as the equity stage-1 loss."],
    ["Daily VaR 95%", "Loss exceeded on only 5% of days", "How bad a normal bad day is; the basis for position limits."],
    ["Daily ES 95%", "Average loss on the worst 5% of days", "VaR says how often; ES says how bad, so the tail is not hidden."],
    ["Position limits", "Stock ≤ 20%, sector ≤ 30%, ≥ 8 effective holdings (1 ÷ Σw²)", "Stop the optimiser betting on noisy return estimates; the original ML optimiser held about four effective stocks."],
    ["Trading cost", "10 bps per unit traded", "All results are net, so high-turnover strategies are not flattered."],
], [3.2, 5.6, 8.0], size=8.5)
doc.add_heading("8.1 Reading the backtest correctly", 2)
bullets([
    f"**Equal weight wins on every risk measure**: highest Sharpe ({t6[0]['sharpe']:.2f}), lowest volatility ({pct(t6[0]['ann_vol'])}), smallest drawdown ({pct(t6[0]['max_dd'])}) and lowest daily VaR ({pct(t6[0]['var95'],2)}). "
    "With 15 nearly uncorrelated stocks, diversification is the dominant 'model'.",
    f"**Traditional Markowitz** doubles volatility ({pct(t6[1]['ann_vol'])}) and drawdown ({pct(t6[1]['max_dd'])}) chasing noisy historical means — classic estimation error.",
    f"**The validation-selected ML portfolio** (5-day Ridge, turnover penalty, no-trade hurdle, 20% stock / 30% sector caps) returns {pct(t6[3]['total_return'])} at Sharpe {t6[3]['sharpe']:.2f}.",
    f"**The 21.2% result** (20-day regime model) is the best of 23 test variants, several added after test results were seen. Its Sharpe ({t6[6]['sharpe']:.2f}) is still below 1/N and the "
    "bootstrap interval for its return advantage over 1/N spans zero (≈ −10 to +15 pp). We report it as exploratory only.",
    "Risk controls still add value: turnover penalties cut average turnover from 58% to 39% per rebalance, and the stock and sector caps prevent the 4-stock concentration of the original optimiser.",
])
callout("Decision", f"Run the equity envelope as a **diversified 1/N core** (₹10 cr first stage of ₹90 cr). On the test window this implies a one-day 95% VaR of about ₹{0.0079909*10:.2f} cr and a drawdown of about ₹{0.0385*10:.2f} cr on ₹10 cr. "
        "Keep ML portfolios in paper trading until a pre-registered prospective test shows higher net Sharpe than 1/N.")
para("**Risks & limitations.** Single 290-day window; synthetic prices with OHLC defects; zero risk-free rate; no market impact or dividends; repeated use of the test window.", size=9.5)
source("Market_Forecasting_and_Portfolio/outputs/portfolio_comparison.csv, daily_returns.csv, paired_bootstrap.csv; outputs/m6_*.csv.")
page_break()

# ================================================================== 9 M7
m7 = F["m7"]; cls = m7["cls"]
doc.add_heading("9. Module 7 — High-frequency trading: order-book signals", 1)
para(f"**Business question.** Can limit-order-book data predict short-horizon moves and improve execution? {m7['rows']:,} order-book events over {m7['days']} trading days; "
     f"classes DOWN {pct(m7['classes']['DOWN'],0)}, UP {pct(m7['classes']['UP'],0)}, FLAT (= NO_MOVE) {pct(m7['classes']['FLAT'],0)}.")
para("**Leakage control:** Future_Return_100ms and Future_Price_100ms build the label, so they are excluded; features are recomputed order-book imbalance (levels 1 and 1–3), spread, depth, "
     "trade flow and arrival/cancellation rates. Splits are whole days: 12 train, 4 validation, 4 test.", size=10)
doc.add_heading("9.1 Direction classification", 2)
table(["Model (test)", "Accuracy", "Macro F1", "Balanced accuracy", "FLAT recall"], [
    ["Class prior", pct(cls["Prior_raw"]["accuracy"]), f"{cls['Prior_raw']['macro_f1']:.3f}", f"{cls['Prior_raw']['balanced_accuracy']:.3f}", pct(cls["Prior_raw"]["flat_recall"])],
    ["Logistic", pct(cls["Logistic_raw"]["accuracy"]), f"{cls['Logistic_raw']['macro_f1']:.3f}", f"{cls['Logistic_raw']['balanced_accuracy']:.3f}", pct(cls["Logistic_raw"]["flat_recall"])],
    ["Gradient boosting", pct(cls["HistGradientBoost_raw"]["accuracy"]), f"{cls['HistGradientBoost_raw']['macro_f1']:.3f}", f"{cls['HistGradientBoost_raw']['balanced_accuracy']:.3f}", pct(cls["HistGradientBoost_raw"]["flat_recall"])],
    ["Class-weighted logistic (selected)", pct(cls["WeightedLogistic_raw"]["accuracy"]), f"{cls['WeightedLogistic_raw']['macro_f1']:.3f}", f"{cls['WeightedLogistic_raw']['balanced_accuracy']:.3f}", pct(cls["WeightedLogistic_raw"]["flat_recall"])]],
    [6.0, 2.4, 2.4, 3.0, 2.6], align_right=(1, 2, 3, 4))
para("Unweighted models reach ~60% accuracy by never predicting FLAT. Class weighting trades 5 points of accuracy for a usable FLAT class and the best macro F1 — "
     "selected on validation macro F1, because a desk must know when *not* to trade.")
doc.add_heading("9.2 From probability to trading signal — backtest under cost stress", 2)
figure("m7_stress", "Figure 9.1 — Mean net return per signal on the 4 test days after spread, fees and slippage.", 13)
para("An XGBoost regression of the 100 ms return feeds a rule: trade only if |expected move| > spread + 1 bp fee + 1 bp edge. The enhanced rule trades 8,073 of 23,898 test events "
     "(34%) and earns **+2.17 bps per signal at base cost, +0.91 bps under moderate stress (1.25× spread + 1.5 bps fee + 0.5 bps slippage), but −0.35 bps under adverse costs.** "
     "These are proxies: timestamps are minute-level, so 100 ms queue position and fills cannot be verified.")
bullets([
    "**Why the trade filter:** crossing the book costs the spread plus a 1 bp fee, so a trade pays only if the expected move beats both. The extra 1 bp edge, chosen on validation, "
    "screens out trades that are positive only on paper. Net return per trade = signal × move − spread − fee − slippage.",
    "**Why the cost stress:** real fills are rarely at the quoted spread. The moderate case must stay positive before any pilot; the adverse case shows how fragile the edge is.",
    "**Why the pilot limits and the 60-session gate:** minute timestamps cannot prove 100 ms fills, so the pilot must generate its own evidence. The limits are governance caps "
    "(the whole pilot stops at a ₹4 lakh loss), not capacity estimates; 60 sessions is about three months of trading days.",
])
callout("Decision", "Budget **₹10 cr HFT capability**: ₹1 cr data engineering and paper replay, ₹2 cr conditional live pilot, ₹7 cr scaling reserve. No live trading until 60 prospective "
        "sessions of event-level replay show positive net results under moderate stress. Pilot limits: ₹2 cr gross inventory, ₹40 lakh per stock, ₹1 lakh daily stop, ₹4 lakh pilot stop, no overnight inventory.")
source("HFT_Advanced/outputs/classification_comparison.csv, per_class_metrics.csv, return_forecast_comparison.csv, policy_stress_comparison.csv, proposed_pilot_controls.csv.")
page_break()

# ================================================================== 10 M8
m8 = F["m8"]; hg = m8["hedge"]
doc.add_heading("10. Module 8 — Derivatives: pricing and hedging", 1)
para("**Business question.** Can ML improve option pricing and help manage derivatives exposure? 10,000 European options.")
doc.add_heading("10.1 Black-Scholes benchmark", 2)
para(f"Our Black-Scholes implementation reproduces the dataset's Black_Scholes_Price to a mean absolute difference of {m8['bs_recompute_mae']:.3f}, validating the formula "
     f"C = S·N(d₁) − K·e^(−rT)·N(d₂). Against Market_Price, Black-Scholes has a test MAE of 5.81 price units. {m8['outside_bounds']} quotes violate no-arbitrage bounds and are kept in the evaluation rather than silently dropped.")
doc.add_heading("10.2 Can ML price better?", 2)
figure("m8_pricing", "Figure 10.1 — Validation MAE of Black-Scholes and five ML challengers (residual and implied-volatility models).", 13)
table(["Pricing approach", "Validation MAE", "Test MAE", "Test RMSE"], [
    ["Black-Scholes (selected)", "6.073", "5.810", "9.553"], ["Ridge on BS residual", "6.079", "5.836", "9.561"], ["Robust boosting on relative residual", "6.112", "5.892", "9.738"],
    ["Random forest on BS residual", "6.168", "6.010", "9.900"], ["Ridge on relative residual", "6.213", "5.944", "9.966"], ["Implied-volatility adjustment", "7.215", "6.949", "10.831"]],
    [7.2, 3.0, 3.0, 3.0], align_right=(1, 2, 3))
para("Market price ≈ Black-Scholes + noise in this dataset, so ML can only fit noise. **We keep Black-Scholes as the transparent pricing engine** — a model-risk win: explainable, auditable, no retraining. "
     "It also gives the Greeks needed to hedge, which the ML pricers do not.")
para(f"**Worked example (put {X8.name}, {X8.Underlying}).** S = {X8.Spot:,.2f}, K = {X8.Strike:,.2f}, T = {X8.Time_to_Maturity:.3f} years, σ = {X8.Volatility*100:.2f}%, r = {X8.Interest_Rate*100:.2f}%. "
     f"d₁ = [ln(S/K) + (r + σ²/2)T] ÷ (σ√T) = {x8_d1:.3f}; d₂ = d₁ − σ√T = {x8_d2:.3f}. Put = K·e^(−rT)·N(−d₂) − S·N(−d₁) = **{x8_put:.2f}** "
     f"(dataset {X8.Black_Scholes_Price:.2f}, market {X8.Market_Price:.2f}). Delta = N(d₁) − 1 = {num(X8.Delta, 3)}: 100 long puts lose about {abs(X8.Delta)*100:.1f} when the stock rises by 1, "
     f"so buying {abs(X8.Delta)*100:.1f} shares makes the position delta-neutral.", size=10)
doc.add_heading("10.3 Greeks and a simple hedge", 2)
table(["Greek (example put, ID 7001075)", "Value", "Meaning"], [
    ["Delta", f"{hg['delta_per_unit']:.3f}", f"Buy ≈{hg['underlying_trade_to_delta_neutralize_100_long_options']:.1f} units of stock to delta-hedge 100 long puts"],
    ["Gamma", f"{hg['gamma_per_unit']:.5f}", "Delta changes slowly; re-hedge on large moves"],
    ["Vega (per 1 vol point)", f"{hg['vega_per_1pct_per_option_unit']:.2f}", "Long puts gain when volatility rises"],
    ["Theta (per day)", f"{hg['theta_per_calendar_day_per_option_unit']:.4f}", "Small daily time decay"],
    ["Rho (per 1 pp rate)", f"{hg['rho_per_1pct_per_option_unit']:.2f}", "Put value falls as rates rise"]], [5.4, 2.4, 9.0])
figure("m8_put", "Figure 10.2 — 100 TITAN shares with and without 100 protective puts, full Black-Scholes repricing at each spot shock.", 13)
para(f"The protective put cuts the −20% shock loss from 53,275 to 27,931 (−{pct(EVS['put_loss_cut'],0)}) for a premium of about {pct(EVS['put_premium_pct'])} of position value, and gives up some upside "
     "(+45,275 vs +53,275 at +20%). That is calculated risk: pay a known premium to cap an unknown loss.")
callout("Decision", "Use Black-Scholes for pricing and Greeks. Fund a **₹50 cr hedging envelope** (₹5 cr first stage) for premium and margin against verified equity exposures, with delta/vega limits and daily full-repricing stress. No speculative derivatives positions.")
source("Calculated_Risk_Modules_1_4_8/outputs/m8_pricing_model_comparison.csv, m8_protective_put_stress.csv; outputs/m10_option_prices_greeks.csv, results.json modules.10.")
page_break()

# ================================================================== 11 M9
doc.add_heading("11. Module 9 — Integrated capital allocation of ₹1,000 crore", 1)
para("This is where the modules meet. We size each envelope by three questions: **is there a validated model signal, does it translate into positive financial value, and how much can we lose "
     "before the evidence arrives?** The budget is fixed at ₹1,000 cr; release is staged.")
figure("m9_alloc", "Figure 11.1 — Budget envelopes (light) and the first-stage caps released now (dark).", 13.5)
doc.add_heading("11.1 Evidence behind each envelope", 2)
table(["Envelope (₹ cr budget / stage 1)", "ML evidence", "Financial metric", "Model gate"],
      [[f"{r.Envelope.replace('HFT research and conditional trading','HFT capability')} ({r.Budget_cr:,.0f} / {r.Stage_cap_cr:g})", r.ML_evidence, r.Financial_metric, r.Model_gate] for r in EV.itertuples()],
      [3.9, 4.8, 5.4, 2.7], size=8)
doc.add_heading("11.2 What risk the first stage takes", 2)
table(["Envelope", "How the downside is measured", "Expected loss ₹ cr", "Stress loss ₹ cr"],
      [[r.Envelope.replace("HFT research and conditional trading", "HFT capability"), r.Downside_basis, f"{r.Stage_expected_loss_cr:.2f}", f"{r.Stage_stress_loss_cr:.2f}"] for r in EV.itertuples()]
      + [["**Total (₹58.1 cr released)**", "", f"**{EVS['stage_expected_loss_cr']:.2f}**", f"**{EVS['stage_stress_loss_cr']:.2f}**"]],
      [4.2, 7.6, 2.5, 2.5], size=8.5, align_right=(2, 3))
para(f"The released ₹58.1 cr has an expected loss of ₹{EVS['stage_expected_loss_cr']:.2f} cr and a stressed loss of ₹{EVS['stage_stress_loss_cr']:.2f} cr — the stress case assumes the fraud programme and hedge premium are entirely lost, "
     "collateral recovers only 50%, and equities suffer a Markowitz-size drawdown. That is 1.3% of the Board's capital: a deliberately small, measurable bet while evidence accumulates.")
doc.add_heading("11.3 Why these sizes", 2)
bullets([
    "**Lending (₹380 cr) is the largest risk envelope** because credit is the one area where ML is validated and calibrated, and expected loss on approved loans (~2.1–2.2% of EAD) sits well below the 8% net-margin assumption in Section 4. The corporate/retail split (220/160) is a business-mix judgement: the models show near-identical approve-tier risk (ECL/EAD 2.1% vs 2.2%).",
    "**Digital banking / fraud (₹150 cr)** funds the platform that the fraud model protects; the model already cuts fraud cost by a third, so this is growth with a proven control.",
    "**Liquidity reserve (₹260 cr, 26%)** is the buffer that lets the risk envelopes operate. The supplementary liquidity file shows the buffer covering the 95th-percentile funding gap 3.9× under base stress and 1.6× even in the extreme scenario, with zero breaches across four scenarios — but treasury must confirm regulatory minima before any transfer from it. "
    "Coverage = liquidity buffer ÷ stressed 95th-percentile funding gap; a ratio above 1 means the buffer survives that stress. Unreleased envelope money also sits in liquid assets until its gate is met.",
    "**Equity (₹90 cr)** is sized as a diversified 1/N sleeve, not an alpha bet; **hedging (₹50 cr)** protects it and other market exposures.",
    "**Wealth / retention (₹60 cr)** stays budgeted but only ₹0.1 cr is released, because churn targeting failed validation; the experiment must prove uplift first.",
    "**HFT (₹10 cr)** is a capability investment, transferred from the liquidity envelope (270 → 260), with zero live trading until fill-level evidence exists.",
])
doc.add_heading("11.4 Stage gates — what releases the next tranche", 2)
table(["Envelope", "Release the next tranche only when…"], [
    ["Corporate / retail lending", "Defaults on pilot loans track predicted PD (calibration within ±2 pp), verified margin − ECL − cost of capital > 0, stressed LGD reviewed"],
    ["Digital banking / fraud", "Realised savings per alert and investigator capacity confirmed over 3 months; false-positive friction audited"],
    ["Wealth / retention", "Randomised test shows churn reduction above break-even (~1.1 pp) with a confidence interval excluding zero"],
    ["Equity", "Prospective, pre-registered test: strategy net Sharpe beats 1/N over ≥ 6 months on clean price data"],
    ["Liquidity reserve", "Treasury confirms LCR/regulatory floor before any transfer out"],
    ["Derivatives hedging", "Real positions, contract multipliers and margin terms verified; hedge reduces stressed loss by more than it costs"],
    ["HFT", "60 prospective sessions of event-level replay with fills; positive net edge under moderate stress; risk and compliance sign-off"]], [4.4, 12.4], size=8.5, bold_first=True)
callout("What would change the allocation", [
    "Shift from **liquidity to lending** if pilot loans perform as predicted and treasury confirms surplus buffer.",
    "Shift from **lending to equity 1/N** if loan margins cannot be verified above ECL plus cost of capital.",
    "Release **wealth** capital only after the randomised experiment proves uplift; release **HFT** scaling only after fills are proven.",
])
doc.add_heading("11.5 How the amounts were decided, and why not an optimiser", 2)
para("**No single ML model or optimiser outputs the crore amounts.** Each module's ML model competes with a simple baseline, and formulas turn the winner's predictions into money "
     "(ECL, fraud cost, Sharpe, NPV, liquidity coverage). That evidence decides **which envelopes may release money now, how much (the stage caps) and what the release could lose**. "
     "The envelope sizes are management judgements under a risk appetite, checked against that evidence and enforced by code.")
para("Data → ML prediction → validation gate → financial metric → stage cap → stage-1 loss → Board approval", size=10, color=BLUE, align=WD_ALIGN_PARAGRAPH.CENTER)
cl, eq = EVS["credit"]["Corporate"], EVS["equity_ew"]
table(["Step", "What happens", "Why"], [
    ["1 Evidence", "Each module's model must beat its baseline on validation data (Section 11.1)", "Only validated signals may influence money"],
    ["2 Size", "Three questions per envelope: is there a validated signal; does it create financial value; how much can we lose before the evidence arrives?",
     "Separates the opportunity (the envelope) from the risk taken now (the stage cap)"],
    ["3 Stage cap", f"₹{EVS['stage_total_cr']:.1f} cr released where models passed or the downside is capped", "Pilots big enough to learn from, small enough to lose"],
    ["4 Stage-1 loss", f"Stage cap × the module's loss rate. Corporate lending: 20 × {pct(cl['ecl_rate_base'],2)} = ₹{20*cl['ecl_rate_base']:.2f} cr expected, "
     f"20 × {pct(cl['ecl_rate_stress'],2)} = ₹{20*cl['ecl_rate_stress']:.2f} cr stressed. Equity: 10 × {pct(-eq['max_dd'],2)} (1/N drawdown) = ₹{-10*eq['max_dd']:.2f} cr; stress uses the "
     f"Markowitz drawdown ({pct(-t6[1]['max_dd'],2)}). Fraud and hedging spend count as fully lost under stress.",
     f"Total ₹{EVS['stage_expected_loss_cr']:.2f} cr expected and ₹{EVS['stage_stress_loss_cr']:.2f} cr stressed ({EVS['stage_stress_loss_cr']/10:.1f}% of the budget), within the risk appetite"],
    ["5 Ledger checks", "run_analysis.py --modules 11 refuses to run unless the envelopes total ₹1,000 cr, each equals its stage cap plus reserve, HFT is 10 / 3 / 7 with liquidity 260, "
     "and automatic live release is zero", "The plan cannot drift silently"],
    ["6 Gates", "The next tranche is released only on financial evidence (Section 11.4)", "Money follows proof, not forecasts"],
], [2.5, 8.8, 5.5], size=8.5)
para("**Why not let an optimiser choose the amounts?** A mean-variance optimiser would maximise Σⱼ wⱼμⱼ − λ·wᵀΣw subject to Σⱼ wⱼ = 1, where μⱼ is the expected return per crore of "
     "business j and Σ their covariance. The modules do not produce comparable μⱼ: credit gives an ECL rate, fraud a cost saving per test batch, equity a Sharpe ratio over 290 days, "
     "HFT basis points per signal and customers CLV in synthetic units. They have different horizons, no common capital base and no covariance between businesses. An optimiser fed these "
     "numbers would return precise-looking weights with no real meaning, and would push capital towards whichever input was most overstated. REVISION_NOTES.md records the choice: the amounts are "
     "\"managerial judgments under a risk appetite, not the solution of a fitted return-maximization problem\".")
source("Proposed_Staged_Board_Allocation_INR_crore.csv; outputs/m9_allocation_evidence.csv (tools/allocation_evidence.py); module outputs cited in Sections 3–10.")
page_break()

# ================================================================== 12 RISKS & GOVERNANCE
doc.add_heading("12. Risks, limitations and model governance", 1)
doc.add_heading("12.1 Risk register", 2)
table(["Risk", "Where", "Impact", "Mitigation"], [
    ["Data limitations (synthetic, unit ambiguity, OHLC defects, minute HFT clocks)", "All, esp. M5–M7", "High", "Use only validated fields; recompute derived values; reconcile units before any live use"],
    ["Model risk — weak or no signal", "M1, M4, M5", "High", "Baselines compete; failed models are not used for decisions; documented gates"],
    ["Test-window re-use / selection bias", "M5, M6, M7", "Medium", "Report validation-selected results first; label best-of-test; require prospective tests"],
    ["Calibration drift", "M2, M3", "Medium", "Quarterly calibration and PSI monitoring; recalibrate on drift"],
    ["Assumption risk (LGD, prevention rate, cost periodicity)", "M1–M4", "Medium", "Sensitivity tables shown for each; stress cases in the allocation"],
    ["Execution risk (fills, latency, market impact)", "M6, M7", "High", "Paper trading, hard loss stops, no overnight HFT inventory"],
    ["Fairness and conduct", "M2, M4", "Medium", "Protected-attribute audit before deployment; human review for adverse decisions"]],
    [5.4, 2.6, 1.6, 7.2], size=8.5)
doc.add_heading("12.2 Model inventory and monitoring", 2)
table(["Model", "Use", "Explainability", "Monitor", "Retrain / review trigger"], [
    ["Calibrated logistic PD", "Lending decisions", "SHAP + coefficients", "Calibration by band, AUC, PSI", "Band default rate off by > 3 pp; PSI > 0.25"],
    ["Cost-thresholded fraud forest / XGBoost", "Investigation queue", "TreeSHAP", "Cost per 1,000 transactions, precision, recall", "Cost above never-flag baseline for 1 month"],
    ["Isolation Forest", "New-pattern monitor", "Anomaly score", "Alert volume, confirmed-fraud share", "Quarterly"],
    ["CLV ridge", "Retention ranking", "Coefficients", "MAE vs realised value", "Annually or on product change"],
    ["Black-Scholes", "Pricing & Greeks", "Closed form", "Pricing error vs quotes; bound violations", "Volatility-surface review monthly"],
    ["1/N equity core", "Portfolio", "Rule-based", "Tracking error, drawdown, VaR", "Quarterly rebalance"],
    ["HFT weighted logistic + XGBoost", "Research only", "Coefficients / feature importance", "Net bps per signal by cost scenario", "Before any pilot"]],
    [3.8, 2.6, 2.6, 3.9, 3.9], size=8)
para("**Why these triggers.** A band whose default rate drifts more than 3 pp from its prediction is off by more than any band was at validation (within 2.5 pp), so it signals drift rather than noise. "
     "A population stability index (PSI) above 0.25 is the common industry rule of thumb for a significant shift in the borrower mix. A fraud model whose cost exceeds the never-flag baseline "
     "is destroying value and must be pulled.", size=10)
para("**Governance principles.** Models inform; accountable humans decide. Every model has a named owner, validation report, and challenger. No model can authorise capital beyond its stage cap. "
     "Model complexity was never rewarded for its own sake: where a simpler model or rule matched performance (prior, 1/N, Black-Scholes, median liquidity forecast) we kept the simpler one.")
page_break()

# ================================================================== 13 CODE GUIDE
doc.add_heading("13. Code guide — reusable Python / Colab framework", 1)
para("All analysis is reproducible from GroupX_Code_v2.zip with free, standard Python packages (no paid APIs). Seed 42 throughout.")
doc.add_heading("13.1 Package structure", 2)
code("""GroupX_Code/
  data/                     source datasets + corrected brief
  src/run_analysis.py       CLI orchestrator: --modules 1,2,3,4,5-6,7,9,10,11 | all
  src/ml_utils.py           reusable splits, metrics, cost threshold, NPV, ECL, SHAP
  src/classification_modules.py   Modules 1-4 (corporate, credit, fraud, customer)
  src/market_modules.py     Modules 5-6 (equity, portfolio) + supplementary liquidity
  src/risk_modules.py       Module 7 HFT + Module 8 derivatives (Black-Scholes, Greeks)
  tools/allocation_evidence.py    Module 9 evidence table (this report, Section 11)
  tools/signal_audit.py           Module 5 signal audit (this report, Section 7.5)
  tools/report_assets.py          rebuilds every figure/table in this report -> report_assets/
  tools/build_report_v2.py, build_deck_v2.py   rebuild this report and the Board deck
  tools/build_report_tex.py       LaTeX edition of this report (same content, XeLaTeX)
  tests/                    51 unit tests (finance identities, leakage, metrics)
  Module_0X_<Name>/         per-module notebook (executed), dataset, outputs, guide
  Research_Extensions/      three standalone challenger pipelines with their own tests
  outputs/ charts/ models/  generated results, figures and fitted models""")
doc.add_heading("13.2 Module numbering", 2)
table(["Official module", "Runner ID", "Implementation"], [
    ["1–4 Corporate, Credit, Fraud, Customer", "1, 2, 3, 4", "classification_modules.py::module1…module4"], ["5–6 Equity, Portfolio", "5-6", "market_modules.py::module5_6"],
    ["7 HFT", "9", "risk_modules.py::module9 (+ Research_Extensions/HFT_Advanced)"], ["8 Derivatives", "10", "risk_modules.py::module10"],
    ["9 Capital allocation", "11", "run_analysis.py::module11 + tools/allocation_evidence.py"], ["Supplementary liquidity", "7", "market_modules.py::module7"]],
    [5.6, 2.4, 8.8], size=9)
doc.add_heading("13.3 Run it", 2)
code("""python -m pip install -r requirements.txt
python src/run_analysis.py --modules all        # ~1 minute; writes outputs/, charts/, models/
python tools/allocation_evidence.py             # Module 9 evidence table
python tools/signal_audit.py                    # Module 5 signal audit (~10 minutes)
python -m unittest discover -s tests -v         # 51 tests

# Research extensions (each from its own folder)
cd Research_Extensions/Calculated_Risk_Modules_1_4_8 && python src/review.py && python -m unittest discover -s tests
cd ../Market_Forecasting_and_Portfolio && python turnover_risk_upgrade.py --output rerun && python -m unittest test_upgrade
cd ../HFT_Advanced && python hft_upgrade.py && python pilot_controls.py && python -m unittest discover -s tests""")
doc.add_heading("13.4 Google Colab", 2)
code("""from google.colab import files; files.upload()      # upload GroupX_Code_v2.zip
!unzip -q GroupX_Code_v2.zip && %cd GroupX_Code
!pip -q install -r requirements.txt
!python src/run_analysis.py --modules all
# then open any Module_0X_<Name>/Module_0X_Analysis.ipynb""")
doc.add_heading("13.5 Reusable building blocks", 2)
para("The same helpers power every module, so a new business line follows the same pattern: split → compare models against a baseline → select on validation → convert to a financial metric → stress → decide.")
code("""import sys; sys.path.insert(0, "src")
from ml_utils import (stratified_split, whole_date_split, binary_metrics, optimal_cost_threshold,
                      operational_cost, scenario_npv, ecl_values, linear_logodds_shap)

tr, va, te = stratified_split(y, seed=42)                   # 60/20/20, class-stratified
tr, va, te = whole_date_split(df.Timestamp)                 # chronological, whole dates
m = binary_metrics(y_te, p_te, threshold=0.5)               # AUC, AP, Brier, precision, recall, F1
th, curve = optimal_cost_threshold(y_va, p_va, miss_cost=10_000, false_cost=500)
lgd, ecl = ecl_values(pd_hat, loan_amount, collateral, recovery=0.7)    # ECL = PD x LGD x EAD
base, fail, exp_npv = scenario_npv(I, revenues, cost, discount, p_success)  # Expected NPV
phi, base_value, names, err = linear_logodds_shap(pipeline, X_tr, X_eval)  # exact linear SHAP""")
doc.add_heading("13.6 Reproducibility check (performed 2 December 2026)", 2)
bullets([
    "In the pinned environment (requirements.txt versions, Python 3.13), --modules all reproduced 1,385 of 1,389 numeric results in results.json exactly; the other 4 are random-forest residual option-pricing errors differing in the 4th decimal (e.g. 6.1679 vs 6.1681), with no effect on any selection. The shipped outputs/ are the original submitted results.",
    "All nine module notebooks and NovaFin_Complete_Analysis.ipynb execute without errors and ship with their outputs.",
    "Unit tests: 51/51 core, 9/9 calculated-risk, 12/12 market, 9/9 HFT pass.",
    "The market extension was re-run end to end and reproduced its portfolio table to within 1e-6.",
    "The Module 5 signal audit (tools/signal_audit.py) was run in the pinned environment and produced the shipped outputs/m5_signal_audit.json. With scikit-learn 1.6.1 only the "
    "random-forest rows differ (third decimal of IC) and no conclusion changes.",
    "On Windows, extract the ZIP to a short folder (e.g. C:\\NovaFin): some research-extension paths exceed the 260-character limit when nested deeply.",
])
page_break()

# ================================================================== APPENDIX
doc.add_heading("Appendix A — Thresholds and why we chose them", 1)
para("Each rule is either selected on validation data or an explicit, stated governance choice. Sections 3–11 give the worked examples.", size=9.5, color=INK2)
table(["Module", "Threshold / rule", "Why this value", "Result"], [
    ["1", "r = max(7%, interest rate + 4 pp); salvage 35% of I₀", "Projects are riskier than the loan funding them; the floor stops a cheap rate flattering a risky project", "Scenario NPVs"],
    ["1", "Fund: model AUC ≥ 0.60, E[NPV] > 0, adverse E[NPV] > 0, P(success) ≥ 0.65, Low/Medium risk", "0.50 is a coin flip; automatic funding must survive a bad scenario", "No initiative qualifies"],
    ["2", "LGD = clip(1 − 0.7 × collateral ÷ EAD, 10%, 90%)", "Collateral-aware instead of a flat 40%; forced sales realise about 70% of value", "Stress at 50% recovery"],
    ["2", "Bands <5 / 5–15 / 15–30 / ≥30% PD", "Brief's bands, kept because observed default is within 2.5 pp of PD in each band", "Bands calibrated"],
    ["2", "Approve: PD < 12%, ECL/EAD < 7%, collateral ≥ 40%", "12% is well below the 19.9% average; 7% leaves room inside the ~8% margin; 40% cover bounds LGD at 72%", "Approve tier defaults 7.6%"],
    ["2", "Reject: PD ≥ 30% or ECL/EAD ≥ 18%", "Very High band (44% defaulted); 18% expected loss exceeds any plausible margin", f"{F['m2']['decisions']['Reject']['loans']:,} loans rejected"],
    ["3", f"Fraud score ≥ {rf['threshold']:.3f} (forest) / {xg['threshold']:.3f} (XGBoost)", "Investigate when p × ₹10,000 > (1 − p) × ₹500, i.e. p > 4.76%; validation scan picks the exact cut", f"−{pct(EVS['fraud_cost_reduction'],0)} cost vs no alerts"],
    ["4", "Churn targeting only if validation AUC ≥ 0.60 and AP ≥ 1.2× prevalence", "Random scores give AUC 0.50 and AP = prevalence; demand a clear margin", "Gate failed → rank by CLV"],
    ["4", "Retention break-even Δ = 0.5% × 1.12 ÷ 50% ≈ 1.1 pp", "Contact cost must be repaid by retained margin, discounted at 12%", "Randomised test"],
    ["5", "Use ML only if validation rank IC > 0.03 and MAE ≤ mean baseline", "Stock picking needs ranking skill; weaker signals rarely survive trading costs", "Failed at every horizon"],
    ["6", "Stock ≤ 20%, sector ≤ 30%, ≥ 8 effective holdings, 2 bps hurdle, 10 bps cost", "Stop bets on noisy means and needless trades; report net returns", "1/N core"],
    ["7", "|Expected move| > spread + 1 bp fee + 1 bp edge", "A trade must pay for crossing the spread and the fee, plus a safety margin (validation-selected)", "+2.17 / −0.35 bps"],
    ["8", "Lowest validation MAE", "Black-Scholes must be allowed to win; it is closed-form and gives the Greeks", "Black-Scholes kept"],
    ["9", "Stage caps total ₹58.1 cr; stress loss ≤ ₹13.4 cr (1.3%)", "Pilots big enough to learn from, small enough to lose while evidence arrives", "₹2.24 cr expected loss"],
    ["12", "PD band off > 3 pp; PSI > 0.25", "Beyond validation error (2.5 pp); common rule of thumb for a population shift", "Recalibrate / review"]],
    [1.2, 5.4, 7.0, 3.2], size=8)
doc.add_heading("Appendix B — Evidence file map", 1)
table(["Module", "Key files (inside GroupX_Code)"], [
    ["1", "outputs/m1_initiative_decisions.csv; Research_Extensions/Calculated_Risk_Modules_1_4_8/outputs/m1_*.csv"],
    ["2", "outputs/m2_loan_decisions.csv, m2_shap_importance.csv, m2_ecl_sensitivity.csv; …/m2_model_comparison.csv, m2_policy_comparison.csv"],
    ["3", "outputs/m3_holdout_fraud_queue.csv, m3_*_threshold_costs.csv, m3_eda_*.csv; …/m3_model_comparison.csv, m3_policy_stress.csv"],
    ["4", "outputs/m4_customer_retention_rank.csv (top-1,000 list), m4_clv_test_predictions.csv; …/m4_*.csv"],
    ["5–6", "outputs/m5_*.csv, m6_*.csv, m5_signal_audit.json (signal audit); Research_Extensions/Market_Forecasting_and_Portfolio/outputs/*.csv"],
    ["7", "outputs/m9_hft_test_signals.csv; Research_Extensions/HFT_Advanced/outputs/*.csv"],
    ["8", "outputs/m10_option_prices_greeks.csv; …/m8_pricing_model_comparison.csv, m8_protective_put_stress.csv"],
    ["9", "Proposed_Staged_Board_Allocation_INR_crore.csv; outputs/m11_board_allocation.csv, m9_allocation_evidence.csv"]], [1.6, 15.2], size=8.5)

doc.save(OUTFILE)
print("saved", OUTFILE)
