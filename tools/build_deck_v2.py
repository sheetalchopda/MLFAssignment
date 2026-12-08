"""Usage (from GroupX_Code, after tools/report_assets.py and tools/allocation_evidence.py):
    python tools/build_deck_v2.py  [root] [outfile]

Build Group9_PPT.pptx — 15-slide Board presentation + Q&A appendix, from verified facts/charts."""
from __future__ import annotations
import json, re, sys
from pathlib import Path
import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
G = ROOT
HERE = ROOT / "report_assets"; HERE.mkdir(exist_ok=True)
CH, TB = HERE / "charts", HERE / "tables"
F = json.load(open(HERE / "facts.json", encoding="utf-8"))
EV = pd.read_csv(G / "outputs" / "m9_allocation_evidence.csv")
EVS = json.load(open(G / "outputs" / "m9_allocation_evidence.json", encoding="utf-8"))
OUTFILE = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "Group9_PPT.pptx"

NAVY, BLUE, INK, INK2, MUTED = RGBColor(0x13, 0x29, 0x3D), RGBColor(0x2A, 0x78, 0xD6), RGBColor(0x0B, 0x0B, 0x0B), RGBColor(0x52, 0x51, 0x4E), RGBColor(0x89, 0x87, 0x81)
PALE, ZEBRA, WHITE, LINE = RGBColor(0xEA, 0xF2, 0xFC), RGBColor(0xF4, 0xF4, 0xF1), RGBColor(255, 255, 255), RGBColor(0xD9, 0xD8, 0xD2)
FONT = "Segoe UI"; FONT_B = "Segoe UI Semibold"
W, H = 13.333, 7.5
prs = Presentation(); prs.slide_width, prs.slide_height = Inches(W), Inches(H)
BLANK = prs.slide_layouts[6]
GROUP = "Group 9"
COVER_TEAM = [("Sheetal Jain", "x2ssj686"), ("Ritu Agarawal", "x2ria170"), ("Vaishnavi Choppakatla", "x2vac396"), ("Swathi Gangarpu", "x2sgv203")]   # cover: name, student ID
TEAM = dict.fromkeys(["open", "m14", "m56", "m78", "close"], GROUP)   # speaker-note header: the whole team presents (no per-module split)
SA = json.load(open(G / "outputs" / "m5_signal_audit.json", encoding="utf-8"))   # tools/signal_audit.py
NUMERIC = re.compile(r"[\s*₹+\-−~≈]*[\d.,]+\s*(%|L|cr|lakh)?(\s*/\s*[\d.,]+)?[\s*]*")
pct = lambda v, d=1: f"{v*100:.{d}f}%".replace("-", "−")   # true minus sign
state = {"n": 0}


def tb(slide, x, y, w, h, text="", size=14, color=INK, bold=False, font=None, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, wrap=True):
    s = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = s.text_frame; tf.word_wrap = wrap
    tf.margin_left = tf.margin_right = Inches(0.02); tf.margin_top = tf.margin_bottom = Inches(0.02); tf.vertical_anchor = anchor
    lines = text if isinstance(text, list) else [text]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.alignment = align
        rich(p, line, size, color, bold, font)
    return s


def rich(p, text, size, color, bold=False, font=None):
    parts = str(text).split("**")
    for i, seg in enumerate(parts):
        if not seg: continue
        r = p.add_run(); r.text = seg; f = r.font; f.size = Pt(size); f.color.rgb = color
        f.bold = bold or (i % 2 == 1); f.name = font or (FONT_B if (bold or i % 2 == 1) else FONT)


def bullets(slide, x, y, w, h, items, size=14, color=INK, gap=6):
    s = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = s.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.02)
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.space_after = Pt(gap)
        rich(p, "▪  " + it if not it.startswith("  ") else it, size, color)
    return s


def rect(slide, x, y, w, h, fill=PALE, line=None, shape=MSO_SHAPE.RECTANGLE):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h)); s.fill.solid(); s.fill.fore_color.rgb = fill
    if line is None: s.line.fill.background()
    else: s.line.color.rgb = line; s.line.width = Pt(0.75)
    s.shadow.inherit = False
    return s


def image(slide, name, x, y, w=None, h=None):
    im = Image.open(CH / f"{name}.png"); ar = im.width / im.height
    if w and h:
        if w / h > ar: w = h * ar
        else: h = w / ar
    elif w: h = w / ar
    else: w = h * ar
    return slide.shapes.add_picture(str(CH / f"{name}.png"), Inches(x), Inches(y), Inches(w), Inches(h))


def table(slide, x, y, w, header, rows, widths, size=11, row_h=0.32, bold_first=False, highlight=None):
    shp = slide.shapes.add_table(len(rows) + 1, len(header), Inches(x), Inches(y), Inches(w), Inches(row_h * (len(rows) + 1)))
    t = shp.table; tot = sum(widths)
    for j, wd in enumerate(widths): t.columns[j].width = Inches(w * wd / tot)
    for i in range(len(rows) + 1): t.rows[i].height = Inches(row_h)
    for j, hd in enumerate(header):
        c = t.cell(0, j); c.fill.solid(); c.fill.fore_color.rgb = NAVY; c.margin_left = c.margin_right = Inches(0.06)
        c.margin_top = c.margin_bottom = Inches(0.03); c.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = c.text_frame.paragraphs[0]; rich(p, hd, size - 1, WHITE, True)
    for i, r in enumerate(rows, start=1):
        for j, v in enumerate(r):
            c = t.cell(i, j); c.fill.solid()
            c.fill.fore_color.rgb = PALE if highlight is not None and i - 1 == highlight else (ZEBRA if i % 2 == 0 else WHITE)
            c.margin_left = c.margin_right = Inches(0.06); c.margin_top = c.margin_bottom = Inches(0.02); c.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = c.text_frame.paragraphs[0]; rich(p, v, size, INK, bold_first and j == 0)
            if j > 0 and NUMERIC.fullmatch(str(v)): p.alignment = PP_ALIGN.RIGHT
    tblPr = shp._element.graphic.graphicData.tbl.tblPr; tblPr.set("bandRow", "0"); tblPr.set("firstRow", "1")
    return shp


def kpi(slide, x, y, w, h, value, label, vsize=26):
    rect(slide, x, y, w, h, PALE)
    tb(slide, x + 0.15, y + 0.1, w - 0.3, h * 0.55, value, size=vsize, color=NAVY, font=FONT_B, anchor=MSO_ANCHOR.BOTTOM)
    tb(slide, x + 0.15, y + h * 0.6, w - 0.3, h * 0.4, label, size=11, color=INK2)


def callout(slide, x, y, w, h, title, text, size=13):
    rect(slide, x, y, w, h, PALE); rect(slide, x, y, 0.07, h, BLUE)
    tb(slide, x + 0.22, y + 0.12, w - 0.35, 0.35, title, size=size, color=NAVY, font=FONT_B)
    if isinstance(text, list): bullets(slide, x + 0.22, y + 0.5, w - 0.35, h - 0.6, text, size=size - 1, gap=7)
    else: tb(slide, x + 0.22, y + 0.5, w - 0.35, h - 0.6, text, size=size - 1, color=INK)


def new(kicker, title, presenter, notes, secs, appendix=False):
    s = prs.slides.add_slide(BLANK); state["n"] += 1
    rect(s, 0, 0, W, 0.09, NAVY)
    tb(s, 0.55, 0.32, 9, 0.3, kicker.upper(), size=11, color=BLUE, font=FONT_B)
    tb(s, 0.55, 0.6, 12.2, 0.7, title, size=26, color=NAVY, font=FONT_B)
    tb(s, 0.55, 7.08, 8, 0.25, f"NovaFin Group Capstone  ·  {GROUP}  ·  synthetic educational data", size=9, color=MUTED)
    tb(s, 12.2, 7.08, 0.6, 0.25, str(state["n"]), size=9, color=MUTED, align=PP_ALIGN.RIGHT)
    head = f"{presenter} — about {secs} seconds" if not appendix else "Q&A reference — not part of the timed 10-minute talk"
    s.notes_slide.notes_text_frame.text = head + "\n\n" + notes
    return s


# ======================================================================= 1 TITLE
s = prs.slides.add_slide(BLANK); state["n"] += 1
rect(s, 0, 0, W, H, NAVY); rect(s, 0.6, 1.2, 0.08, 4.6, BLUE)
tb(s, 0.95, 1.2, 10, 0.4, "NOVAFIN GROUP  |  BOARD PRESENTATION  |  DECEMBER 2026", size=12, color=RGBColor(0x9E, 0xC5, 0xF4), font=FONT_B)
tb(s, 0.95, 1.75, 11.5, 1.8, "₹1,000 crore: where machine learning earns the right to deploy capital", size=38, color=WHITE, font=FONT_B)
tb(s, 0.95, 3.75, 11, 0.6, "Nine modules, one decision chain: data → ML prediction → financial metric → risk → decision", size=17, color=RGBColor(0xCD, 0xE2, 0xFB))
tb(s, 0.95, 4.65, 11, 0.4, GROUP, size=16, color=WHITE, font=FONT_B)
for k, (n, i) in enumerate(COVER_TEAM):
    tb(s, 0.95 + (k % 2) * 4.6, 5.15 + (k // 2) * 0.42, 4.5, 0.4, [f"**{n}**  ·  {i}"], size=13, color=RGBColor(0xCD, 0xE2, 0xFB))
tb(s, 0.95, 6.7, 11.5, 0.3, "Synthetic educational data. Dataset money in INR lakh unless context says otherwise; Board capital in INR crore.", size=12, color=RGBColor(0xCD, 0xE2, 0xFB))
s.notes_slide.notes_text_frame.text = (f"{GROUP}: {', '.join(n for n, _ in COVER_TEAM)} — about 25 seconds\n\nGood morning. The Board has given us one thousand crore and one question: how do we use machine learning "
    "to grow while keeping credit, fraud, market, liquidity and derivatives risk under control? Over the next ten minutes we will show you where we recommend deploying the money, "
    "what risk that takes, and how each risk is controlled — and we will be candid about where machine learning helps and where it does not.")

# ======================================================================= 2 ANSWER
s = new("The answer first", "Budget ₹1,000 cr now; release ₹58 cr where models are proven", TEAM["open"],
        "Here is our answer up front. We budget the full thousand crore across eight envelopes, but release only fifty-eight crore now — into areas where a model has passed validation "
        "or where the downside is capped. That first stage carries about two point two crore of expected loss, and about thirteen crore in a severe stress — one point three percent of the budget. "
        "Every envelope then scales only when its own financial evidence arrives.", 40)
kpi(s, 0.55, 1.5, 2.9, 1.25, "₹1,000 cr", "Budgeted across 8 envelopes")
kpi(s, 3.6, 1.5, 2.9, 1.25, "₹58.1 cr", "Released now (stage 1)")
kpi(s, 6.65, 1.5, 2.9, 1.25, f"₹{EVS['stage_expected_loss_cr']:.1f} cr", "Expected loss on stage 1")
kpi(s, 9.7, 1.5, 3.05, 1.25, f"₹{EVS['stage_stress_loss_cr']:.1f} cr", "Stressed loss (1.3% of budget)")
for i, (t_, body) in enumerate([
    ("Where", "Lending ₹380 cr · Digital & fraud ₹150 cr · Liquidity ₹260 cr · Equity ₹90 cr · Wealth ₹60 cr · Hedging ₹50 cr · HFT capability ₹10 cr"),
    ("What risk", "Mainly credit loss on approved loans (≈2.2% of exposure) and programme spend that may not pay back; equity held as a diversified core"),
    ("How controlled", "Each envelope has a named financial gate — lending margin after ECL, realised fraud savings, randomised retention uplift, prospective Sharpe, verified HFT fills")]):
    callout(s, 0.55 + i * 4.1, 3.1, 3.95, 3.3, t_, body, size=18)

# ======================================================================= 3 FRAMEWORK
s = new("How we decided", "One decision chain, validated the same way in every module", TEAM["open"],
        "Every module follows the same chain. We predict something, turn it into a financial metric like expected NPV or expected credit loss, stress it, and only then decide. "
        "Three disciplines run through everything: models are chosen on validation data only; a simple baseline always competes, and wins when it should; and decision thresholds come "
        "from economics, never a default fifty-percent cut-off. We also explain every model we deploy with SHAP.", 40)
table(s, 0.55, 1.5, 8.2, ["Module", "Prediction", "Financial metric", "Decision"], [
    ["1 Corporate", "P(success)", "Expected NPV", "Fund / Review / Reject"], ["2 Credit", "PD", "ECL = PD × LGD × EAD", "Approve / Review / Reject"],
    ["3 Fraud", "Fraud score", "₹10k·FN + ₹500·FP", "Investigate threshold"], ["4 Customer", "Churn, CLV", "Value at risk", "Who to contact"],
    ["5–6 Equity", "Forward return", "Net Sharpe, VaR", "Portfolio choice"], ["7 HFT", "UP/DOWN/FLAT", "Net bps after costs", "Research / pilot"],
    ["8 Derivatives", "Option price", "Error vs Black-Scholes", "Pricing & hedge"], ["9 Capital", "All modules", "Stage-1 loss", "₹1,000 cr plan"]],
    [1.6, 1.5, 2.1, 2.0], size=12, row_h=0.5, bold_first=True)
callout(s, 9.05, 1.5, 3.75, 5.25, "Validation discipline — and why", [
    "**Chosen on validation**, reported on test — so the test stays honest", "**Time order**, labels purged — no learning from the future",
    "**Baselines compete** (prior, mean, 1/N, Black-Scholes) — complexity must earn its place", "**Leaky fields removed** — not known at decision time",
    "**Economic thresholds**, not 0.5 — errors cost different amounts", "**SHAP** for deployed models — decisions must be explainable"], size=13)

# ======================================================================= 4 M1
m1 = F["m1"]
s = new("Module 1 · Corporate finance", "No initiative earns automatic funding; seven go to due diligence", TEAM["m14"],
        "Module one: which of a hundred and eighty initiatives should we fund? Exploratory analysis shows low-risk projects succeed most often — eighty-nine percent — and that ROI rises with business growth. "
        "But no model could predict success better than a coin toss; the historical success rate wins. So the decision rests on expected NPV. Under our base case, none is positive; seven turn positive "
        "in an optimistic case, and five of those are low or medium risk. We send those seven to due diligence and fund none automatically. The key sensitivity: if operating cost is a three-year total "
        "rather than annual, ten projects turn positive — so confirming that assumption is the most valuable next step.", 45)
image(s, "m1_npv", 0.55, 1.55, w=6.6)
kpi(s, 7.5, 1.55, 2.55, 1.2, "0.50", "Best validation AUC — the prior wins", vsize=24)
kpi(s, 10.2, 1.55, 2.6, 1.2, "89% vs 70%", "Success: Low risk vs Medium/High", vsize=22)
table(s, 7.5, 3.0, 5.3, ["Decision", "Rule", "Count"], [["Fund", "Positive adverse NPV + validated model", "0"], ["Review", "Positive optimistic NPV", "7"], ["Reject", "Negative even if optimistic", "173"]],
      [1.1, 3.2, 0.9], size=12, row_h=0.42)
callout(s, 7.5, 4.85, 5.3, 1.95, "Board takeaway", ["Fund 0, review 7 (5 low/medium risk). Confirm cost periodicity: as a 3-year total, 10 turn positive.",
        "**Why none is funded:** no model beats chance (AUC 0.50 vs 0.60 gate), and a failure loses far more than a success earns — initiative 1075 needs 82% success odds to break even; it has 77%."], size=12)

# ======================================================================= 5 M2
m2 = F["m2"]; d2 = m2["decisions"]
s = new("Module 2 · Credit risk", "A calibrated PD model lets us approve 1,597 loans at 7.6% default", TEAM["m14"],
        "Credit is where machine learning works best. A calibrated logistic model scores every loan with a probability of default; test AUC is point seven five five, and it is well calibrated — "
        "in every risk band the observed default rate matches the predicted PD. SHAP shows the drivers are the ones a credit officer expects: loan size, credit score, debt-to-income, income and past default. "
        "Expected credit loss is PD times LGD times exposure. Our approve tier — about sixteen hundred loans — defaults at seven point six percent against twenty percent overall, with expected loss "
        "around two percent of exposure. We start with a twenty crore corporate and fifteen crore retail pilot.", 45)
image(s, "m2_shap_bands", 0.55, 1.5, w=7.6)
table(s, 8.4, 1.55, 4.4, ["Decision", "Loans", "Default", "ECL/EAD"], [
    [k, f"{v['loans']:,}", pct(v["observed"]), pct(v["ecl_rate"])] for k, v in d2.items()], [1.3, 1.0, 1.0, 1.1], size=12, row_h=0.42)
kpi(s, 8.4, 3.45, 2.1, 1.2, f"{m2['test']['roc_auc']:.3f}", "Test ROC-AUC", vsize=24)
kpi(s, 10.65, 3.45, 2.15, 1.2, pct(m2["ecl_rate"]), "Portfolio ECL / EAD", vsize=24)
callout(s, 0.55, 4.8, 12.25, 1.95, "Decision", ["Approve PD < 12% with ECL/EAD < 7% and collateral ≥ 40%; manual review in between; reject PD ≥ 30% or ECL/EAD ≥ 18%. Pilot ₹20 cr corporate + ₹15 cr retail.",
        f"**Why these cut-offs:** 12% is well below the {pct(m2['default_rate'])} average; a 7% expected loss still fits inside an ~8% lending margin; 40% collateral bounds the loss; "
        f"at PD ≥ 30%, {pct(m2['bands']['Very High']['observed'],0)} actually defaulted. ECL = PD × LGD × EAD, with LGD from each loan's collateral."], size=13)

# ======================================================================= 6 M3
m3 = F["m3"]; rf = m3["rf"]
s = new("Module 3 · Fraud detection", "Cost-based fraud alerts cut operating cost by a third", TEAM["m14"],
        "Fraud is rare — two point three percent — and a missed fraud costs twenty times a false alarm. So we pick the alert threshold that minimises expected cost, not a fifty-percent cut-off. "
        "That threshold is very low, about four percent, and on test it cuts operational cost from fourteen point three lakh to under nine point six lakh per six thousand transactions — a third. "
        "We compared this with Isolation Forest, which needs no labels: given the same alert budget, it catches forty-six frauds instead of seventy and costs two point four lakh more. "
        "SHAP and the data agree: transactions far above a customer's usual amount are the big tell — almost ten percent of those are fraud.", 45)
image(s, "m3_cost", 0.55, 1.5, w=6.5)
image(s, "m3_eda", 0.55, 4.35, w=6.5)
kpi(s, 7.35, 1.55, 2.65, 1.2, f"{rf['threshold']:.3f}", "Cost-optimal threshold (not 0.5)", vsize=24)
kpi(s, 10.15, 1.55, 2.65, 1.2, f"−{EVS['fraud_cost_reduction']*100:.0f}%", "Fraud cost vs no alerts", vsize=24)
table(s, 7.35, 3.0, 5.45, ["Approach", "Frauds caught", "Cost"], [["Never flag", "0 / 143", "₹14.30 L"], ["Isolation Forest", "46 / 143", "₹11.98 L"],
      ["Supervised + cost threshold", "70 / 143", "₹9.56 L"]], [2.6, 1.5, 1.35], size=12, row_h=0.42, highlight=2)
callout(s, 7.35, 4.85, 5.45, 1.95, "Decision", ["Monitored investigation queue; Isolation Forest watches for new patterns. ₹5 cr first stage.",
        f"**Why so low a threshold:** a miss costs 20× an alert, so investigating pays once P(fraud) > 500 ÷ 10,500 ≈ 4.8%. **No auto-blocking:** {pct(1 - rf['precision'], 0)} of alerts are genuine customers."], size=12)

# ======================================================================= 7 M4
m4 = F["m4"]; sg = m4["segments"]
s = new("Module 4 · Customer analytics", "Churn can't be predicted, so we target the 1,000 most valuable customers", TEAM["m14"],
        "Customer analytics. Churn is rare — under two percent — and our models cannot predict it: test AUC is below point five. A model that says nobody leaves is ninety-eight percent accurate and useless. "
        "Customer lifetime value, on the other hand, is almost perfectly predictable. So to answer the Board's question — if we can call only a thousand customers, who? — we call the thousand with the "
        "highest CLV: they sit in the Protect and Priority-retention quadrants and hold forty-two percent of all customer value. And we randomise: half get the offer, half do not, so we learn whether the call "
        "actually changes behaviour. It pays back if churn falls by about one point one percentage points.", 45)
image(s, "m4_segments", 0.55, 1.45, w=7.0, h=5.45)
kpi(s, 7.75, 1.55, 2.45, 1.2, f"{m4['churn_test_auc']:.2f}", "Churn test AUC — gate failed", vsize=24)
kpi(s, 10.35, 1.55, 2.45, 1.2, f"{m4['clv_r2']:.4f}", "CLV model R²", vsize=24)
table(s, 7.75, 3.0, 5.05, ["Quadrant", "Customers", "In top 1,000"], [
    ["Protect", f"{sg['Protect']['customers']:,}", f"{sg['Protect']['top1000']:.0f}"], ["Priority retention", f"{sg['Priority retention']['customers']:,}", f"{sg['Priority retention']['top1000']:.0f}"],
    ["Maintain", f"{sg['Maintain']['customers']:,}", "0"], ["Low-cost intervention", f"{sg['Low-cost intervention']['customers']:,}", "0"]], [2.4, 1.3, 1.35], size=12, row_h=0.38)
callout(s, 7.75, 4.95, 5.05, 1.8, "Who to call", [f"Top 1,000 by CLV = {pct(m4['top_share_clv'],0)} of value. **Why CLV:** churn fails its gate (AUC {m4['churn_test_auc']:.2f} vs 0.60); CLV is near-exact.",
        "**Why randomise:** only a hold-out group proves the call changed behaviour. Pays back above ≈1.1 pp churn cut. ₹0.1 cr."], size=12)

# ======================================================================= 8 M5
m5 = F["m5"]
s = new("Module 5 · Equity forecasting", "Machine learning could not pick winning stocks", TEAM["m56"],
        "Module five asks whether machine learning can pick stocks. We were careful about leakage: features known at today's close, trades at tomorrow's close, overlapping labels purged, and only clean "
        "price and volume data — half the OHLC rows were internally inconsistent. We tried five, ten and twenty-day horizons and several model families. Validation looked mildly promising, but none of it "
        "survived to the test period, and none passed our gate. When we actually bought the model's top five stocks, we made seven point four percent, against seventeen and a half for simply holding all fifteen.", 45)
image(s, "m5_ic", 0.55, 1.5, w=7.4)
kpi(s, 8.3, 1.55, 2.2, 1.2, pct(m5["top5_net"]), "ML top-5 picks, net", vsize=24)
kpi(s, 10.6, 1.55, 2.2, 1.2, pct(m5["eq_net"]), "Hold all 15 equally", vsize=24)
bullets(s, 8.3, 3.0, 4.5, 2.3, ["No horizon clears rank IC > 0.03 out of sample", "Every model's error is worse than a constant mean", f"{m5['ohlc_bad']:,} inconsistent OHLC rows — Close/Volume only",
                                "6 algorithms, 39 features: no signal (App. G)"], size=13)
callout(s, 0.55, 5.15, 12.25, 1.6, "Decision", ["ML stock selection is not approved for capital. Keep the pipeline as a research challenger; re-test on clean, new price data.",
        "**Why:** picking stocks needs ranking skill — rank IC > 0.03, the usual floor for a signal that survives trading costs. None passed, and the prices behave like random walks (App. G), so a bigger model only fits noise."], size=13)

# ======================================================================= 9 M6
t6 = F["m6"]["table"]
s = new("Module 6 · Portfolio backtest", "Equal weight beats Markowitz and ML on risk-adjusted return", TEAM["m56"],
        "So how should we build the equity portfolio? We backtested equal weight, traditional Markowitz and ML-driven portfolios on the same two hundred and ninety days, net of trading costs. "
        "Equal weight wins on every risk measure: Sharpe one point eight four, the lowest volatility, the smallest drawdown and the lowest value-at-risk. Markowitz doubles the risk by chasing noisy averages. "
        "The ML portfolio our validation actually selected made twelve point eight percent. One variant made twenty-one percent — but it was the best of twenty-three we tried on the same test period, "
        "so we treat it as exploratory, not evidence. Our recommendation is a diversified equal-weight core.", 50)
image(s, "m6_curves", 0.55, 1.45, w=6.9)
table(s, 7.75, 1.5, 5.05, ["Strategy", "Return", "Sharpe", "Day VaR95"], [
    ["Equal weight (1/N)", pct(t6[0]["total_return"]), f"{t6[0]['sharpe']:.2f}", pct(t6[0]["var95"], 2)], ["Markowitz", pct(t6[1]["total_return"]), f"{t6[1]['sharpe']:.2f}", pct(t6[1]["var95"], 2)],
    ["ML (original)", pct(t6[2]["total_return"]), f"{t6[2]['sharpe']:.2f}", pct(t6[2]["var95"], 2)], ["ML + controls (val.-selected)", pct(t6[3]["total_return"]), f"{t6[3]['sharpe']:.2f}", pct(t6[3]["var95"], 2)],
    ["20D ML (best of 23, exploratory)", pct(t6[6]["total_return"]), f"{t6[6]['sharpe']:.2f}", pct(t6[6]["var95"], 2)]], [2.45, 0.9, 0.8, 0.9], size=11, row_h=0.44, highlight=0)
callout(s, 7.75, 4.35, 5.05, 2.4, "Decision", ["1/N equity core: ₹10 cr first stage of ₹90 cr (one-day VaR ≈ ₹0.08 cr). ML stays in paper trading until a pre-registered test beats 1/N.",
        "**Why 1/N wins:** the 15 stocks barely move together (corr 0.004), so spreading evenly removes most risk; Markowitz bets on noisy average returns. Sharpe = mean ÷ s.d. of daily net return × √252."], size=12)

# ======================================================================= 10 M7
s = new("Module 7 · High-frequency trading", "A thin HFT edge: enough for a pilot budget, not trading capital", TEAM["m78"],
        "High-frequency trading. Using order-book imbalance, spread and trade flow — and never the future-return fields that define the label — a class-weighted model predicts up, down or flat "
        "with macro-F1 of point five, against point two for guessing. Turning that into a trading rule — trade only when the expected move beats spread, fees and an extra basis point — earns about "
        "two basis points per trade at base cost and still about one under moderate stress, but turns negative under adverse costs. And the data has minute timestamps, so we cannot prove hundred-millisecond fills. "
        "We therefore fund a ten crore capability: one for data, two for a tightly limited pilot, seven held in reserve. No live trading yet.", 45)
image(s, "m7_stress", 0.55, 1.5, w=6.9)
kpi(s, 7.75, 1.55, 2.45, 1.2, "0.496", "Macro F1 (prior 0.197)", vsize=24)
kpi(s, 10.35, 1.55, 2.45, 1.2, "8,073", "Signals of 23,898 test events", vsize=24)
table(s, 7.75, 3.0, 5.05, ["Stage", "₹ cr", "Gate"], [["Data & paper replay", "1", "Verified event clocks"], ["Controlled live pilot", "2", "60 sessions, positive net"], ["Scaling reserve", "7", "Fills, capacity, Board"]],
      [2.2, 0.6, 2.25], size=12, row_h=0.42)
callout(s, 7.75, 4.85, 5.05, 1.9, "Pilot limits", ["₹2 cr gross · ₹40 lakh per stock · ₹1 lakh daily stop · ₹4 lakh pilot stop · no overnight positions.",
        "**Why so tight:** the edge is +2.17 bps at base cost but −0.35 bps under adverse costs, and minute timestamps cannot prove 100 ms fills."], size=12)

# ======================================================================= 11 M8
hg = F["m8"]["hedge"]
s = new("Module 8 · Derivatives", "Black-Scholes beats every ML pricer; puts cap the downside", TEAM["m78"],
        "Derivatives. Our Black-Scholes implementation matches the dataset's own theoretical prices almost exactly. We then asked whether machine learning could price the market better — five different "
        "approaches. None beat Black-Scholes on validation, so we keep the simple, transparent formula as our pricing engine. Where options really add value is hedging: on a hundred TITAN shares, a protective "
        "put cuts a twenty-percent crash loss roughly in half, for a premium of under four percent of the position. We fund a fifty crore hedging envelope, five crore first stage, against real exposures only.", 45)
image(s, "m8_pricing", 0.55, 1.5, w=6.1)
image(s, "m8_put", 6.85, 1.5, w=5.95)
table(s, 0.55, 4.6, 6.1, ["Greek (example put)", "Value", "Use"], [["Delta", f"{hg['delta_per_unit']:.3f}", f"Buy {hg['underlying_trade_to_delta_neutralize_100_long_options']:.0f} shares to hedge 100 puts"],
      ["Vega / vol pt", f"{hg['vega_per_1pct_per_option_unit']:.2f}", "Gains if volatility rises"], ["Theta / day", f"{hg['theta_per_calendar_day_per_option_unit']:.4f}", "Small time decay"]],
      [1.7, 1.0, 3.4], size=11, row_h=0.38)
callout(s, 6.85, 4.6, 5.95, 2.15, "Decision", [f"Keep Black-Scholes for pricing and Greeks. ₹50 cr hedging envelope (₹5 cr stage 1). The put cuts the −20% loss by {pct(EVS['put_loss_cut'],0)} for a ≈{pct(EVS['put_premium_pct'])} premium.",
        "**Why Black-Scholes:** lowest validation error of six pricers, closed-form and auditable, and it gives the Greeks needed to hedge. Market ≈ BS + noise, so ML only fits noise."], size=12)

# ======================================================================= 12 M9
s = new("Module 9 · Integrated allocation", "₹1,000 crore across eight envelopes, released in evidence-gated stages", TEAM["close"],
        "Now the integrated decision. The full thousand crore is budgeted. Lending gets the most because credit is where our model is proven. The liquidity reserve of two hundred and sixty crore is the "
        "buffer that lets the risk businesses operate — our stress test shows it covers the stressed funding gap almost four times. Equity is a diversified core with a hedging envelope beside it. "
        "Wealth and HFT stay mostly in reserve until experiments prove value. The table on the right is what we are actually asking you to put at risk today: fifty-eight crore, with about two crore expected loss.", 50)
image(s, "m9_alloc", 0.55, 1.45, w=6.7)
rows = [[r.Envelope.replace("HFT research and conditional trading", "HFT capability").replace("Digital banking / fraud", "Digital / fraud"), f"{r.Budget_cr:,.0f}", f"{r.Stage_cap_cr:g}", f"{r.Stage_expected_loss_cr:.2f}", f"{r.Stage_stress_loss_cr:.2f}"] for r in EV.itertuples()]
rows.append(["**Total**", "**1,000**", f"**{EVS['stage_total_cr']:.1f}**", f"**{EVS['stage_expected_loss_cr']:.2f}**", f"**{EVS['stage_stress_loss_cr']:.2f}**"])
table(s, 7.5, 1.5, 5.3, ["Envelope", "Budget", "Stage 1", "Exp. loss", "Stress"], rows, [2.0, 0.85, 0.8, 0.85, 0.8], size=11, row_h=0.43)
tb(s, 7.5, 5.95, 5.3, 0.8, "₹ crore. Stage-1 loss = stage cap × loss rate: approve-tier ECL for lending, 1/N drawdown for equity, full loss of spend or premium where benefit is unproven.", size=10, color=INK2)
callout(s, 0.55, 4.75, 6.7, 2.0, "Why these sizes", ["**No optimiser or ML model sets the amounts:** ML shows which businesses have evidence; sizes are judgements under a ₹13.4 cr stress-loss limit (App. H).",
        "**Lending largest:** the only validated, calibrated model; ECL ≈ 2.2% vs ~8% margin. **Liquidity 26%:** covers the stressed funding gap 1.6–3.9×.",
        "**Equity, wealth, HFT mostly held back:** their ML failed or is unproven."], size=12)

# ======================================================================= 13 GATES
s = new("Risk control", "Each envelope scales only when its own evidence arrives", TEAM["close"],
        "How do we control the risk? Every envelope has a specific gate before the next tranche is released — and they are financial tests, not model scores. Lending needs pilot defaults to track predicted PD and "
        "margins to beat expected loss and cost of capital. Fraud needs realised savings. Retention needs a randomised test that beats break-even. Equity needs a prospective test that beats equal weight. "
        "And money moves between envelopes on evidence — for example, from liquidity to lending if the pilot loans behave as predicted.", 40)
table(s, 0.55, 1.5, 8.0, ["Envelope", "Release the next tranche only when…"], [
    ["Lending", "Pilot defaults track PD (±2 pp) and margin − ECL − cost of capital > 0"], ["Digital / fraud", "Realised savings per alert and investigator capacity confirmed (3 months)"],
    ["Wealth", "Randomised test beats ~1.1 pp break-even, interval excludes zero"], ["Equity", "Pre-registered prospective test: net Sharpe above 1/N for ≥ 6 months"],
    ["Liquidity", "Treasury confirms regulatory floor before any transfer"], ["Hedging", "Real positions and contract terms verified; hedge benefit > cost"],
    ["HFT", "60 sessions of event-level replay with fills; positive under moderate stress"]], [1.6, 6.4], size=12, row_h=0.62, bold_first=True)
callout(s, 8.85, 1.5, 3.95, 4.95, "What would move money", [
    "**Liquidity → lending** if pilot loans perform as predicted and treasury confirms surplus",
    "**Lending → 1/N equity** if loan margins cannot be verified above ECL + cost of capital",
    "**Wealth, HFT** scale only after the experiment or fills prove value",
    "**Why financial gates, not model scores:** a model can score well and still lose money"], size=14)

# ======================================================================= 14 LIMITS & GOVERNANCE
s = new("Risks & governance", "We report weak models honestly and keep humans accountable", TEAM["close"],
        "We want to be candid about limitations. The data is synthetic, with unit ambiguities and some defective prices. Two targets — initiative success and churn — have no usable signal, and we did not "
        "pretend otherwise. Test periods were reused across iterations, so we lead with validation-selected results. Our governance answer: every model has an owner, a challenger and monitoring triggers; "
        "no model can release capital beyond its stage cap; and where a simpler approach matched the complex one — the prior, equal weight, Black-Scholes — we kept the simpler one.", 40)
bullets(s, 0.55, 1.55, 6.0, 5.2, ["**Data:** synthetic; unit ambiguity; 52% inconsistent OHLC rows; minute-level HFT clocks; no option quote dates",
                                  "**Model risk:** initiative success and churn are unpredictable — decisions use NPV scenarios and CLV instead",
                                  "**Selection bias:** test windows reused — validation-selected results reported first, best-of-test labelled",
                                  "**Assumptions:** LGD, fraud prevention rate, cost periodicity — each stress-tested",
                                  "**Execution:** fills, latency and market impact unverified — paper trading and hard stops"], size=14, gap=10)
table(s, 6.9, 1.55, 5.9, ["Model", "Monitor", "Trigger"], [["PD (logistic)", "Calibration by band, PSI", "Band off > 3 pp"], ["Fraud (forest/XGB)", "Cost per 1,000 txns", "Above no-alert cost"],
      ["CLV (ridge)", "MAE vs realised", "Annual"], ["Black-Scholes", "Error vs quotes", "Monthly vol review"], ["1/N equity", "Tracking error, VaR", "Quarterly"]], [1.8, 2.2, 1.9], size=12, row_h=0.48)
callout(s, 6.9, 4.65, 5.9, 2.1, "Principle", "Models inform, accountable humans decide. Complexity was never rewarded for its own sake — the prior, 1/N and Black-Scholes won where they deserved to.", size=13)

# ======================================================================= 15 ASKS
s = new("Decisions requested", "Three approvals today", TEAM["close"],
        "To close, we ask the Board for three approvals. First, the eight envelopes as the thousand-crore plan, with fifty-eight crore released now. Second, the stage gates — no envelope scales without its "
        "own financial evidence and independent risk sign-off. Third, the governance package: model inventory, quarterly monitoring and retraining triggers. Thank you — we are happy to take questions.", 35)
for i, (n_, t_, b_) in enumerate([("1", "Approve the plan", "₹1,000 cr across eight envelopes; release ₹58.1 cr stage 1 (≈₹2.2 cr expected loss)"),
                                  ("2", "Approve the gates", "No envelope scales beyond stage 1 without its named financial evidence and independent risk sign-off"),
                                  ("3", "Mandate governance", "Model inventory, quarterly monitoring (calibration, PSI, cost per alert, tracking error) and retraining triggers")]):
    y = 1.6 + i * 1.65
    rect(s, 0.55, y, 12.25, 1.4, PALE); rect(s, 0.55, y, 0.07, 1.4, BLUE)
    tb(s, 0.85, y + 0.25, 0.8, 0.9, n_, size=36, color=BLUE, font=FONT_B)
    tb(s, 1.75, y + 0.22, 10.8, 0.45, t_, size=19, color=NAVY, font=FONT_B)
    tb(s, 1.75, y + 0.72, 10.8, 0.6, b_, size=14, color=INK)

# ======================================================================= APPENDIX
s = new("Appendix A · Module 1 & 3 detail", "Exploratory analysis and SHAP explanations", "", "M1 EDA and challenger SHAP (the selected prior has zero SHAP by construction); M3 fraud drivers from TreeSHAP on 600 test transactions.", 0, appendix=True)
image(s, "m1_eda", 0.55, 1.5, w=6.3); image(s, "m1_shap", 0.55, 3.75, w=5.6)
image(s, "m3_shap", 7.0, 1.5, w=5.8)
tb(s, 7.0, 4.4, 5.8, 2.3, ["**M1:** the logistic challenger (validation AUC 0.47) associates risk rating, business unit and operating cost with success — associations in a no-skill model, not drivers.",
                           "**M3:** amount and amount relative to the customer's history dominate — matching the EDA (9.6% fraud above 5× average)."], size=12)

s = new("Appendix B · Portfolio detail", "All test strategies, with VaR and expected shortfall", "", "Full M6 comparison including min-variance and historical-mean controls with the same constraints.", 0, appendix=True)
table(s, 0.55, 1.5, 12.25, ["Strategy", "Net return", "Volatility", "Sharpe", "Max DD", "VaR 95", "ES 95"],
      [[r["strategy"], pct(r["total_return"]), pct(r["ann_vol"]), f"{r['sharpe']:.2f}", pct(r["max_dd"]), pct(r["var95"], 2), pct(r["es95"], 2)] for r in t6],
      [4.6, 1.2, 1.2, 1.0, 1.2, 1.1, 1.1], size=12, row_h=0.45, highlight=0)
image(s, "m6_sharpe", 0.55, 5.25, h=1.65)
tb(s, 4.6, 5.35, 8.2, 1.5, "Same 290 test sessions, 10 bps per unit traded. The 20D regime variant is the best of 23 test variants and was added after test results were seen; its return advantage over 1/N has a bootstrap interval spanning zero.", size=12, color=INK2)

s = new("Appendix C · Capital evidence", "What each envelope rests on", "", "Evidence table produced by tools/allocation_evidence.py from module outputs.", 0, appendix=True)
table(s, 0.55, 1.35, 12.25, ["Envelope", "ML evidence", "Financial metric", "Gate"],
      [[r.Envelope.replace("HFT research and conditional trading", "HFT capability"), r.ML_evidence, r.Financial_metric, r.Model_gate] for r in EV.itertuples()],
      [1.9, 4.1, 4.4, 1.85], size=9.5, row_h=0.6)

s = new("Appendix D · Thresholds", "Every numeric rule and why we chose it", "",
        "Each threshold is either selected on validation data or an explicit governance choice. If asked about a single number, give the reason in the right-hand column; "
        "the report's Appendix A and the module sections carry the worked examples.", 0, appendix=True)
table(s, 0.55, 1.4, 12.25, ["M", "Rule", "Why this value"], [
    ["1", "Fund: model AUC ≥ 0.60, adverse E[NPV] > 0, P(success) ≥ 0.65, Low/Medium risk", "0.50 is a coin flip; automatic funding must survive a bad scenario. Best AUC was 0.50, so none qualify"],
    ["1", "Discount rate r = max(7%, interest rate + 4 pp)", "A project is riskier than the loan that funds it; the floor stops a cheap rate flattering a risky project"],
    ["2", "PD bands <5 / 5–15 / 15–30 / ≥30%", "Brief's bands, kept: observed default is within 2.5 pp of predicted PD in every band"],
    ["2", "Approve PD < 12%, ECL/EAD < 7%, collateral ≥ 40%; reject PD ≥ 30% or ECL/EAD ≥ 18%", "12% ≪ 19.9% average; 7% fits inside an ~8% margin; 40% cover bounds LGD at 72%; ≥ 30% PD: 44% defaulted"],
    ["3", f"Investigate if fraud score ≥ {rf['threshold']:.3f}", "Pays when p × ₹10,000 > (1 − p) × ₹500, i.e. p > 4.8%; the validation cost scan sets the exact cut"],
    ["4", "Churn targeting needs AUC ≥ 0.60 and AP ≥ 1.2× prevalence", "Random scores give AUC 0.50 and AP = prevalence; demand a margin. Failed → rank by CLV + randomised test"],
    ["5", "ML stock picks only if rank IC > 0.03 and MAE ≤ mean", "Picking needs ranking skill, not R²; weaker signals rarely survive costs. Failed at every horizon"],
    ["6", "Stock ≤ 20%, sector ≤ 30%, ≥ 8 effective names; 10 bps cost", "Stops bets on noisy means (original ML held ~4 effective stocks); all returns are net of costs"],
    ["7", "Trade only if |expected move| > spread + 1 bp fee + 1 bp", "A trade must pay for crossing the spread and the fee, plus a safety margin chosen on validation"],
    ["8", "Pricing engine = lowest validation MAE", "Black-Scholes was allowed to win and did; closed-form, auditable, gives the Greeks"],
    ["9", "Stage caps ₹58.1 cr; stress loss ≤ ₹13.4 cr (1.3%)", "Pilots big enough to learn from, small enough to lose while evidence arrives"]],
    [0.45, 5.0, 6.8], size=10.5, row_h=0.46)

s = new("Appendix E · Data audit", "Data limitations we designed around", "", "Dataset-level issues and treatment.", 0, appendix=True)
table(s, 0.55, 1.45, 12.25, ["Dataset", "Rows", "Issue", "Treatment"], [
    ["strategic_initiatives", "180", "Tiny sample; cost periodicity unstated", "Scenario NPV; prior wins"], ["nova_loans", "5,000", "No Loan_ID; default horizon & rate timing unknown", "Customer_ID proxy; rate excluded"],
    ["nova_transactions", "30,000", "2.28% fraud; label latency unknown", "Chronological whole-date splits"], ["nova_customers", "5,000", "1.78% churn; no signal; IDs don't join", "CLV ranking; policy-level integration"],
    ["nova_market_data", "21,855", "52% inconsistent OHLC; macro varies within a date", "Close/Volume only; purged walk-forward"], ["nova_hft_orderbook", "120,000", "Minute timestamps; FLAT = NO_MOVE", "Future fields excluded; proxy P&L only"],
    ["nova_options", "10,000", "No quote date; 359 out-of-bound quotes", "Kept in evaluation; BS bounds"], ["nova_liquidity (suppl.)", "1,216", "Not in corrected brief's package", "Used only for reserve stress"]],
    [2.4, 1.1, 4.6, 4.15], size=11, row_h=0.5)

s = new("Appendix F · Code & reproducibility", "Reusable Python / Colab framework", "", "Point examiners to the code guide in Section 13 of the report.", 0, appendix=True)
tb(s, 0.55, 1.5, 6.0, 0.4, "Run everything", size=15, color=NAVY, font=FONT_B)
box = rect(s, 0.55, 1.95, 6.0, 2.6, RGBColor(0xF2, 0xF2, 0xEF))
tb(s, 0.7, 2.05, 5.8, 2.4, ["pip install -r requirements.txt", "python src/run_analysis.py --modules all", "python tools/allocation_evidence.py", "python tools/signal_audit.py",
                            "python -m unittest discover -s tests -v", "",
                            "# Colab: upload zip, unzip, then the same commands"], size=12, font="Consolas", color=INK)
bullets(s, 6.9, 1.5, 5.9, 5.0, ["**src/** — orchestrator + reusable helpers (splits, metrics, cost threshold, NPV, ECL, SHAP)", "**Module_0X_<Name>/** — executed notebook, data, outputs per module",
                                 "**Research_Extensions/** — three challenger pipelines, own tests", "**Verified 2 Dec 2026:** 1,385 / 1,389 results identical in pinned env; 81 / 81 tests pass; all notebooks execute",
                                 "Seed 42; free packages only; no paid APIs"], size=13, gap=10)
table(s, 0.55, 4.8, 6.0, ["Official module", "Runner ID"], [["1–4 Corporate, Credit, Fraud, Customer", "1–4"], ["5–6 Equity, Portfolio", "5-6"], ["7 HFT  ·  8 Derivatives", "9  ·  10"], ["9 Capital allocation  ·  liquidity (suppl.)", "11  ·  7"]], [4.4, 1.6], size=11, row_h=0.36)

# ----------------------------------------------------------------------- G: M5 signal audit (tools/signal_audit.py)
sa_a, sa_s, sa_r = SA["data_checks"], SA["statistics"], SA["robustness"]
sag = pd.DataFrame(SA["models"]); n_big = int(sag.n_features.max())
rf_in = lambda small: sag[(sag.model == "Random forest") & (sag.feature_set.str.contains("submitted") == small)].in_sample_ic.iloc[0]
s = new("Appendix G · Module 5 signal audit", "Why a better algorithm or more features won't help", "",
        f"If asked why we did not try a better algorithm or more features: we did. Six algorithms, from Ridge to a neural network, with the 3 submitted features and with {n_big} engineered features, "
        "using only the training and validation period so the test window stayed blind. The more complex the model, the better it fits the past, but none ranks stocks on unseen data. "
        f"One neural network looked significant once (t = {SA['best_looking']['t_stat']:.1f}); it failed on 10 other random seeds and 4 other time splits, and a shuffled-data placebo shows the same spread. "
        "The data explains why: the stocks are uncorrelated with each other, returns follow a random walk and the 'market' columns are random per row. "
        "The fix would be better information (fundamentals, more stocks, longer history), not a better model. Details: report Section 7.5; code: tools/signal_audit.py.", 0, appendix=True)
image(s, "m5_signal_audit", 0.55, 1.45, w=7.6)
table(s, 8.45, 1.5, 4.35, ["The data itself", "Result"], [
    ["Stock-to-stock correlation", f"{sa_a['avg_pairwise_corr']:.3f} (real ≈ 0.2–0.5)"],
    ["Variance ratio, 5 / 20 days", f"{sa_a['variance_ratio_5']:.2f} / {sa_a['variance_ratio_20']:.2f} (random walk = 1)"],
    ["'Market' values per date", f"{max(sa_a['macro_distinct_values_per_date_median'].values())} (should be 1)"],
    ["Past return → next return", f"|autocorrelation| ≤ {max(abs(v) for v in sa_a['autocorr_lags_1_10_range']):.3f}"]], [1.95, 2.4], size=11, row_h=0.46)
kpi(s, 8.45, 3.95, 4.35, 1.1, f"{sa_r['seeds_t_above_2']} of 10", f"new-seed re-runs repeat the 't = {SA['best_looking']['t_stat']:.1f}' result", vsize=24)
callout(s, 0.55, 5.3, 12.25, 1.45, "Answer", f"No. The prices behave like independent random walks, so no algorithm or feature set can find a pattern. More complex models only fit the past better "
        f"(random forest {rf_in(True):.2f} → {rf_in(False):.2f} on training data, ≈ 0 on unseen data). What would help is new information (fundamentals, more stocks, longer history), not a new model.", size=13)

# ----------------------------------------------------------------------- H: how the allocation was decided
s = new("Appendix H · How the allocation was decided", "ML supplies the evidence; judgement under a risk limit sets the amounts", "",
        "If asked which model decided the allocation: none by itself. Each module's ML model competes with a simple baseline; formulas turn the result into money "
        "(ECL, fraud cost, Sharpe, coverage). That evidence decides which envelopes may release money now and what the release could lose. The crore amounts are management judgements under "
        f"a ₹{EVS['stage_stress_loss_cr']:.1f} cr stress-loss appetite. We did not use an optimiser because the modules' outputs are not comparable returns; the weights would be precise but meaningless. "
        "run_analysis.py --modules 11 refuses to run unless the ledger totals ₹1,000 cr and every stage cap plus reserve equals its envelope. Report Section 11.5 has the full story.", 0, appendix=True)
tb(s, 0.55, 1.4, 12.25, 0.35, "Data  →  ML prediction  →  validation gate  →  financial metric  →  stage cap  →  stage-1 loss  →  Board approval", size=13, color=BLUE, font=FONT_B)
cr = EVS["credit"]
table(s, 0.55, 1.9, 7.6, ["Envelope (₹ cr: budget / stage 1)", "Why this size"], [
    ["Lending 380 / 35", f"Only validated, calibrated model; approve-tier ECL {pct(cr['Corporate']['ecl_rate_base'])}–{pct(cr['Retail']['ecl_rate_base'])} vs ~8% margin"],
    ["Digital / fraud 150 / 5", f"Growth protected by a proven control (−{pct(EVS['fraud_cost_reduction'],0)} fraud cost)"],
    ["Liquidity 260 / 0", "Buffer for the risk businesses: covers the stressed funding gap 1.6–3.9×"],
    ["Equity 90 / 10", "Diversified 1/N sleeve; ML failed its gate, so no stock-picking bet"],
    ["Wealth 60 / 0.1", "Churn model failed; a randomised test must prove uplift first"],
    ["Hedging 50 / 5", "Protects market exposures; the premium is the maximum loss"],
    ["HFT 10 / 3", "Capability only: data 1, pilot 2, reserve 7; no live trading yet"]], [2.55, 5.05], size=11, row_h=0.5, bold_first=True)
callout(s, 8.45, 1.9, 4.35, 4.85, "Why not an optimiser?", [
    "Mean-variance would maximise Σ wμ − λ·wᵀΣw. It needs **comparable expected returns μ** for every business.",
    "Our modules give an ECL rate, a cost saving per batch, a Sharpe over 290 days, bps per signal and CLV in synthetic units — **different horizons, no common base**.",
    f"So we cap what stage 1 can lose instead: **loss = stage cap × loss rate**, e.g. 20 × {pct(cr['Corporate']['ecl_rate_base'],2)} = ₹{20*cr['Corporate']['ecl_rate_base']:.2f} cr. "
    f"Total ₹{EVS['stage_expected_loss_cr']:.2f} cr expected, ₹{EVS['stage_stress_loss_cr']:.2f} cr stressed.",
    "**The code checks the ledger:** --modules 11 refuses to run unless envelopes total ₹1,000 cr and every stage cap plus reserve equals its envelope."], size=13)
tb(s, 0.55, 6.05, 7.6, 0.85, "Envelope sizes are management judgements under a risk appetite (REVISION_NOTES.md), checked against this evidence. Money moves on evidence: liquidity → lending if pilots perform; lending → 1/N equity if margins cannot be verified.", size=11, color=INK2)

# ----------------------------------------------------------------------- I: key formulas and why we use them
s = new("Appendix I · Key formulas", "What each formula measures and why we use it", "",
        "Reference for viva questions on terms: PD is the probability of default, LGD the share lost after collateral, EAD the amount owed at default, and ECL their product. "
        "The study guides' Formulas & glossary page defines 66 terms with worked examples.", 0, appendix=True)
table(s, 0.55, 1.4, 12.25, ["Measure", "Formula", "What it means / why we use it"], [
    ["ECL (M2)", "PD × LGD × EAD", "Average loss to price and provision for; PD = chance of default, EAD = amount owed"],
    ["LGD (M2)", "clip(1 − 0.7 × collateral ÷ EAD, 10%, 90%)", "Share lost after selling collateral; uses each loan's own collateral"],
    ["Expected NPV (M1)", "p × NPV(success) + (1 − p) × NPV(failure)", "Penalises projects whose failure loss is large"],
    ["Break-even p (M1)", "−NPV(failure) ÷ (NPV(success) − NPV(failure))", "Success odds a project needs before it adds value"],
    ["Fraud cost (M3)", "₹10,000 × FN + ₹500 × FP", "The brief's objective; flag when p > 500 ÷ 10,500 = 4.8%"],
    ["Retention break-even (M4)", "Δ = 0.5% × 1.12 ÷ 50% ≈ 1.1 pp", "Smallest churn cut for which calling customers pays"],
    ["Rank IC (M5)", "Spearman corr(predicted rank, actual rank)", "Stock picking needs the order right, not R²"],
    ["Sharpe (M6)", "mean(daily) ÷ s.d.(daily) × √252", "Return per unit of risk; compares strategies fairly"],
    ["VaR / ES 95% (M6)", "5th-percentile daily loss / average beyond it", "How bad a bad day is, and how bad the tail is"],
    ["Net HFT edge (M7)", "move − spread − fee − slippage", "Only edge left after trading costs is real"],
    ["Black-Scholes put (M8)", "K e^(−rT) N(−d₂) − S N(−d₁)", "Transparent price; delta N(d₁) − 1 sets the hedge"],
    ["Liquidity coverage (M9)", "buffer ÷ stressed 95th-percentile gap", "Above 1 means the reserve survives the stress"]],
    [2.6, 4.4, 5.25], size=10.5, row_h=0.41, bold_first=True)


prs.save(OUTFILE)
print("saved", OUTFILE, "slides", state["n"])
