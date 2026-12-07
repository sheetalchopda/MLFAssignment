"""Build verified facts, tables and charts for the NovaFin v2 report and deck.

Usage (from GroupX_Code):  python tools/report_assets.py   -> report_assets/{charts,tables,facts.json}

Reads ONLY the submitted, reproduced outputs in GroupX_Code (core outputs/ and the
three Research_Extensions output folders) plus the source datasets. The few new
numbers (M1 challenger SHAP, M3 fraud SHAP, EDA cuts, M6 strategy table) are
computed here with the project's own split/SHAP helpers and SEED=42, so they are
reproducible and do not alter any submitted result.
"""
from __future__ import annotations
import json, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib

warnings.filterwarnings("ignore")
ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
G = ROOT
HERE = ROOT / "report_assets"; HERE.mkdir(exist_ok=True)
OUT, RX = G / "outputs", G / "Research_Extensions"
CR, MK, HF = RX / "Calculated_Risk_Modules_1_4_8" / "outputs", RX / "Market_Forecasting_and_Portfolio" / "outputs", RX / "HFT_Advanced" / "outputs"
CH = HERE / "charts"; TB = HERE / "tables"
CH.mkdir(exist_ok=True); TB.mkdir(exist_ok=True)
sys.path.insert(0, str(G / "src"))
import run_analysis as ra                         # noqa: E402  (preprocessor, SEED)
from ml_utils import stratified_split, whole_date_split, linear_logodds_shap  # noqa: E402

R = json.load(open(OUT / "results.json", encoding="utf-8"))["modules"]
F: dict = {}

# ---------------------------------------------------------------- chart style
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, GRAY, LIGHTBLUE, RED = "#2a78d6", "#eb6834", "#1baf7a", "#b9b7ae", "#9ec5f4", "#d03b3b"
plt.rcParams.update({
    "font.family": "Segoe UI", "font.size": 9.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.titlelocation": "left", "axes.titlepad": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "legend.frameon": False, "legend.fontsize": 9, "figure.dpi": 100, "savefig.dpi": 220,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.08, "figure.facecolor": "white", "axes.facecolor": "white",
})


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(CH / f"{name}.png")
    plt.close(fig)


def hbar(ax, labels, values, colors, fmt="{:.3f}", pad=0.01):
    y = np.arange(len(labels))
    ax.barh(y, values, color=colors, height=0.62)
    ax.set_yticks(y, [str(l).replace("_", " ") for l in labels])
    ax.invert_yaxis()
    span = max(abs(v) for v in values) or 1
    for yi, v in zip(y, values):
        ax.text(v + (pad * span if v >= 0 else -pad * span), yi, fmt.format(v), va="center",
                ha="left" if v >= 0 else "right", color=INK, fontsize=8.5)
    grid(ax, "x")


def raw_feature(name, raw_cols):
    base = name.split("__", 1)[-1]
    for c in sorted(raw_cols, key=len, reverse=True):
        if base == c or base.startswith(c + "_"):
            return c
    return base


# =============================================================== MODULE 1
si = pd.read_csv(G / "data" / "strategic_initiatives.csv")
dec1 = pd.read_csv(OUT / "m1_initiative_decisions.csv")
m1 = R["1"]
F["m1"] = {
    "n": len(si), "success_rate": float(si.Historical_Success.mean()),
    "inv_mean": float(si.Initial_Investment.mean()), "inv_median": float(si.Initial_Investment.median()),
    "inv_min": float(si.Initial_Investment.min()), "inv_max": float(si.Initial_Investment.max()),
    "roi_mean": float(si.Expected_ROI.mean()), "roi_min": float(si.Expected_ROI.min()), "roi_max": float(si.Expected_ROI.max()),
    "growth_roi_corr": m1["eda_correlations"]["growth_vs_roi"], "inv_success_corr": m1["eda_correlations"]["investment_vs_success"],
    "decisions": m1["by_decision"], "sensitivity": m1["sensitivity_counts"], "selected": m1["selected_model"],
    "test_auc": m1["test"]["roc_auc"],
}
risk_tab = si.groupby("Risk_Rating").agg(n=("Initiative_ID", "size"), success=("Historical_Success", "mean"),
                                        roi=("Expected_ROI", "mean"), inv=("Initial_Investment", "mean")).reindex(["Low", "Medium", "High"])
bu_tab = si.groupby("Business_Unit").agg(n=("Initiative_ID", "size"), inv=("Initial_Investment", "mean"),
                                        roi=("Expected_ROI", "mean"), success=("Historical_Success", "mean"),
                                        growth=("Business_Growth", "mean")).sort_values("roi", ascending=False)
q = pd.qcut(si.Initial_Investment, 4, labels=["Q1 (smallest)", "Q2", "Q3", "Q4 (largest)"])
inv_q = si.groupby(q, observed=True).Historical_Success.mean()
risk_tab.to_csv(TB / "m1_risk.csv"); bu_tab.to_csv(TB / "m1_bu.csv"); inv_q.to_csv(TB / "m1_invq.csv")
F["m1"]["risk_success"] = risk_tab.success.round(3).to_dict()
F["m1"]["invq_success"] = {str(k): float(v) for k, v in inv_q.items()}

fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.2), gridspec_kw={"wspace": 0.38})
ax = axs[0]; ax.hist(si.Initial_Investment, bins=15, color=BLUE, edgecolor="white", linewidth=1.2)
ax.yaxis.get_major_locator().set_params(integer=True); ax.set_title("Investment distribution"); ax.set_xlabel("Initial investment (source units)"); ax.set_ylabel("Initiatives"); grid(ax)
ax = axs[1]; ax.scatter(si.Business_Growth, si.Expected_ROI, s=14, color=BLUE, alpha=0.75, edgecolor="white", linewidth=0.4)
ax.set_title("Growth vs ROI"); ax.set_xlabel("Business growth (%)"); ax.set_ylabel("Expected ROI (%)"); grid(ax, "both")
ax.text(0.03, 0.95, f"r = {F['m1']['growth_roi_corr']:.2f}", transform=ax.transAxes, va="top", color=INK, fontsize=9)
ax = axs[2]; vals = (risk_tab.success * 100).values
ax.bar(risk_tab.index, vals, color=BLUE, width=0.6); grid(ax)
for i, v in enumerate(vals): ax.text(i, v + 1.5, f"{v:.0f}%", ha="center", color=INK, fontsize=8.5)
ax.set_title("Success rate by risk rating"); ax.set_ylabel("Historical success (%)"); ax.set_ylim(0, 100)
save(fig, "m1_eda")

mc1 = pd.read_csv(CR / "m1_model_comparison.csv")
v = mc1[mc1.split == "validation"].set_index("model").auc
order = ["TrainPrior", "EngineeredLogistic", "ShallowForest", "ShallowBoost"]
fig, ax = plt.subplots(figsize=(6.4, 2.6))
hbar(ax, ["Training prior (selected)", "Engineered logistic", "Shallow forest", "Shallow boosting"], [v[o] for o in order],
     [BLUE, GRAY, GRAY, GRAY])
ax.axvline(0.5, color=MUTED, linestyle="--", linewidth=1); ax.set_xlim(0, 0.75)
ax.set_xlabel("Validation ROC-AUC (0.50 = no skill)"); ax.set_title("Initiative success: no model beats the prior")
save(fig, "m1_models")

# M1 challenger SHAP (diagnostic; the selected prior has zero attributions by construction)
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
X1 = si.drop(columns=["Historical_Success", "Initiative_ID", "Revenue_Year1", "Revenue_Year2", "Revenue_Year3", "Expected_ROI"])
y1 = si.Historical_Success
tr, va, te = stratified_split(y1, 42)
lg = Pipeline([("prep", ra.preprocessor(X1)), ("clf", LogisticRegression(max_iter=1500, random_state=42))]).fit(X1.iloc[tr], y1.iloc[tr])
phi, base, names, err = linear_logodds_shap(lg, X1.iloc[tr], X1.iloc[np.concatenate([va, te])])
agg = pd.DataFrame(np.abs(phi), columns=[raw_feature(n, X1.columns) for n in names]).T.groupby(level=0).sum().T.mean()
Xt = lg.named_steps["prep"].transform(X1.iloc[np.concatenate([va, te])])
sign = {}
for j, n in enumerate(names):
    rf = raw_feature(n, X1.columns)
    if n.startswith("num__"):
        sign[rf] = "higher → more likely" if lg.named_steps["clf"].coef_[0][j] > 0 else "higher → less likely"
    else:
        sign.setdefault(rf, "category effect")
s1 = agg.sort_values(ascending=False).rename("mean_abs_shap").to_frame()
s1["direction"] = [sign[k] for k in s1.index]
s1.to_csv(TB / "m1_shap_challenger.csv")
from sklearn.metrics import roc_auc_score
F["m1"]["challenger_val_auc"] = float(roc_auc_score(y1.iloc[va], lg.predict_proba(X1.iloc[va])[:, 1]))
F["m1"]["shap_top"] = [(k, float(r.mean_abs_shap), r.direction) for k, r in s1.head(5).iterrows()]
F["m1"]["shap_additivity_error"] = err
fig, ax = plt.subplots(figsize=(6.4, 3.0))
top = s1.head(8)
hbar(ax, list(top.index), list(top.mean_abs_shap), [BLUE] * len(top), fmt="{:.2f}")
ax.set_xlabel("Mean |SHAP| (log-odds), logistic challenger"); ax.set_title("What the challenger associates with success")
save(fig, "m1_shap")

scen = pd.read_csv(CR / "m1_scenario_comparison.csv")
F["m1"]["scenarios"] = dict(zip(scen.scenario, scen.positive_expected_npv.astype(int)))
fig, ax = plt.subplots(figsize=(6.4, 2.7))
labs = ["3-yr base (team case)", "3-yr optimistic", "Op. cost = 3-yr total", "5-yr, flat yr-3 revenue", "5-yr adverse"]
vals = list(scen.positive_expected_npv)
hbar(ax, labs, vals, [BLUE, GRAY, GRAY, GRAY, GRAY], fmt="{:.0f}")
ax.set_xlabel("Initiatives with positive expected NPV (of 180)"); ax.set_title("Expected-NPV verdict depends on cash-flow assumptions")
save(fig, "m1_npv")

# =============================================================== MODULE 2
ld = pd.read_csv(OUT / "m2_loan_decisions.csv")
m2 = R["2"]
bands = ld.groupby("Risk_Category").agg(loans=("Predicted_PD", "size"), mean_pd=("Predicted_PD", "mean"),
                                       observed=("Observed_Default", "mean"), ecl=("ECL", "sum"), ead=("EAD", "sum")).reindex(["Low", "Medium", "High", "Very High"])
bands["ecl_rate"] = bands.ecl / bands.ead
bands["ecl_share"] = bands.ecl / bands.ecl.sum()
bands.to_csv(TB / "m2_bands.csv")
dec2 = ld.groupby("Decision").agg(loans=("Predicted_PD", "size"), mean_pd=("Predicted_PD", "mean"), observed=("Observed_Default", "mean"),
                                 ecl=("ECL", "sum"), ead=("EAD", "sum")).reindex(["Approve", "Review", "Reject"])
dec2["ecl_rate"] = dec2.ecl / dec2.ead
dec2.to_csv(TB / "m2_decisions.csv")
F["m2"] = {"n": len(ld), "default_rate": m2["default_rate"], "selected": m2["selected_model"],
           "test": {k: m2["test"][k] for k in ["roc_auc", "average_precision", "brier"]},
           "avg_pd": m2["average_pd"], "ecl_rate": m2["weighted_ecl_rate"], "test_ecl_rate": m2["test_ecl_rate"],
           "bands": bands[["loans", "mean_pd", "observed", "ecl_rate"]].round(4).to_dict("index"),
           "decisions": dec2[["loans", "mean_pd", "observed", "ecl_rate"]].round(4).to_dict("index"),
           "ecl_sens": m2["ecl_sensitivity"], "with_rate_auc": m2["with_rate_test_auc_logistic"], "no_rate_auc": m2["no_rate_test_auc_logistic"]}
sh2 = pd.read_csv(OUT / "m2_shap_importance.csv")
F["m2"]["shap"] = sh2.head(8).values.tolist()
fig, axs = plt.subplots(1, 2, figsize=(10, 2.9), gridspec_kw={"wspace": 0.45})
hbar(axs[0], list(sh2.feature.head(8)), list(sh2.mean_abs_shap.head(8)), [BLUE] * 8, fmt="{:.3f}")
axs[0].set_xlabel("Mean |SHAP| (probability of default)"); axs[0].set_title("PD drivers (selected model)")
ax = axs[1]; x = np.arange(4); w = 0.38
ax.bar(x - w / 2, bands.mean_pd * 100, w, color=GRAY, label="Mean predicted PD")
ax.bar(x + w / 2, bands.observed * 100, w, color=BLUE, label="Observed default rate")
for xi, (a, b) in enumerate(zip(bands.mean_pd * 100, bands.observed * 100)):
    ax.text(xi - w / 2, a + 1, f"{a:.0f}%", ha="center", fontsize=8, color=INK2)
    ax.text(xi + w / 2, b + 1, f"{b:.0f}%", ha="center", fontsize=8, color=INK)
ax.set_xticks(x, [f"{i}\n(n={int(n):,})" for i, n in zip(bands.index, bands.loans)])
ax.set_ylabel("%"); ax.set_title("Risk bands are calibrated"); ax.legend(loc="upper left"); grid(ax); ax.set_ylim(0, 55)
save(fig, "m2_shap_bands")

pol = pd.read_csv(CR / "m2_policy_comparison.csv")
pt = pol[(pol.split == "test") & (pol.segment == "All")][["policy", "selected_count", "observed_default_rate", "predicted_ecl_rate_recovery50"]]
pt.to_csv(TB / "m2_policy.csv", index=False)
F["m2"]["policy"] = pt.round(4).values.tolist()

# =============================================================== MODULE 3
tx = pd.read_csv(G / "data" / "nova_transactions.csv")
m3 = R["3"]
tx["amount_ratio"] = tx.Amount / tx.Historical_Avg_Transaction
F["m3"] = {"n": len(tx), "fraud_rate": float(tx.Fraud_Flag.mean()), "frauds": int(tx.Fraud_Flag.sum())}
eda = {}
for col in ["Transaction_Type", "Merchant_Category", "Location"]:
    eda[col] = tx.groupby(col).Fraud_Flag.mean().sort_values(ascending=False)
ratio_bins = pd.cut(tx.amount_ratio, [0, 1, 2, 3, 5, np.inf], labels=["≤1×", "1–2×", "2–3×", "3–5×", ">5×"])
eda["Amount vs customer average"] = tx.groupby(ratio_bins, observed=True).Fraud_Flag.mean()
age_bins = pd.cut(tx.Account_Age_Months, [-1, 6, 12, 24, 60, np.inf], labels=["≤6m", "7–12m", "13–24m", "25–60m", ">60m"])
eda["Account age"] = tx.groupby(age_bins, observed=True).Fraud_Flag.mean()
for k, s in eda.items():
    s.to_csv(TB / f"m3_eda_{k.replace(' ', '_')}.csv")
F["m3"]["eda"] = {k: {str(i): float(v) for i, v in s.items()} for k, s in eda.items()}
fig, axs = plt.subplots(1, 4, figsize=(12, 2.9), gridspec_kw={"wspace": 0.55})
avg = F["m3"]["fraud_rate"] * 100
for ax, key, title in zip(axs, ["Transaction_Type", "Location", "Amount vs customer average", "Account age"],
                          ["By transaction type", "By location", "By amount ÷ customer avg", "By account age"]):
    s = eda[key] * 100
    hbar(ax, [str(i) for i in s.index], list(s.values), [BLUE] * len(s), fmt="{:.1f}%")
    ax.axvline(avg, color=MUTED, linestyle="--", linewidth=1); ax.set_title(title); ax.set_xlim(0, max(s.max() * 1.35, avg * 1.3))
axs[0].set_xlabel(f"Fraud rate (%) — dashed = overall {avg:.1f}%")
save(fig, "m3_eda")

cost = {"Never flag": m3["never_flag_cost_inr"], "Isolation Forest (unsupervised)": m3["anomaly_at_validation_matched_budget"]["test_cost"],
        "Random Forest + cost threshold": m3["holdout_cost_inr"]}
ps = pd.read_csv(CR / "m3_policy_stress.csv")
xg = ps[(ps.model == "XGBoost") & (ps.split == "test") & (ps.scenario == "Brief assumptions")].iloc[0]
cost["XGBoost + cost threshold"] = float(xg.cost)
F["m3"]["cost_lakh"] = {k: v / 1e5 for k, v in cost.items()}
F["m3"]["flag_all_lakh"] = m3["flag_all_cost_inr"] / 1e5
F["m3"]["rf"] = {"threshold": m3["threshold_selected_on_validation"], **{k: m3["test_at_selected_threshold"][k] for k in ["precision", "recall", "f1", "roc_auc", "average_precision"]},
                 "confusion": m3["test_at_selected_threshold"]["confusion"], "alerts": m3["holdout_alert_count"]}
F["m3"]["xgb"] = {"threshold": float(xg.threshold), "alerts": int(xg.alerts), "tp": int(xg.tp), "fp": int(xg.fp), "fn": int(xg.fn),
                  "precision": float(xg.precision), "recall": float(xg.recall)}
mc3 = pd.read_csv(CR / "m3_model_comparison.csv")
F["m3"]["auc"] = {f"{r.model}_{r.split}": [float(r.auc), float(r.ap)] for r in mc3.itertuples()}
F["m3"]["iso"] = {"roc_auc": m3["test_anomaly_roc_auc"], "ap": m3["test_anomaly_pr_auc"], **m3["anomaly_at_validation_matched_budget"]}
F["m3"]["rf_val_auc"] = m3["validation"]["RandomForest"]["roc_auc"]
F["m3"]["xgb_val_cost"] = float(ps[(ps.model == "XGBoost") & (ps.split == "validation") & (ps.scenario == "Brief assumptions")].cost.iloc[0])
fig, ax = plt.subplots(figsize=(6.4, 2.6))
labs = list(cost.keys()); vals = [v / 1e5 for v in cost.values()]
hbar(ax, labs, vals, [GRAY, ORANGE, BLUE, BLUE], fmt="₹{:.2f} lakh")
ax.set_xlim(0, 17.5); ax.set_xlabel("Test operational cost = ₹10,000 × missed fraud + ₹500 × false alert")
ax.set_title("Supervised models beat anomaly detection on cost")
save(fig, "m3_cost")

th = pd.read_csv(OUT / "m3_randomforest_threshold_costs.csv").sort_values("threshold")
th = th[th.threshold <= 0.3]
fig, ax = plt.subplots(figsize=(6.4, 2.6))
ax.plot(th.threshold, th.cost / 1e5, color=BLUE, linewidth=2)
t0 = m3["threshold_selected_on_validation"]; c0 = th.iloc[(th.threshold - t0).abs().argmin()].cost / 1e5
ax.scatter([t0], [c0], s=46, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
ax.annotate(f"selected {t0:.3f}\n₹{c0:.2f} lakh (validation)", (t0, c0), xytext=(0.11, c0 + 6), fontsize=8.5, color=INK,
            arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.8))
ax.set_xlabel("Fraud-score threshold"); ax.set_ylabel("Validation cost (₹ lakh)"); grid(ax)
ax.set_title("Threshold chosen by minimum expected cost, not 0.5")
save(fig, "m3_threshold")

# M3 SHAP for the supervised random forest (TreeExplainer on the fitted forest inside the calibrated wrapper)
try:
    import shap
    d3 = tx.copy(); d3["time"] = pd.to_datetime(d3.Timestamp, format="mixed"); d3 = d3.sort_values("time").reset_index(drop=True)
    d3["amount_vs_history"] = d3.Amount / d3.Historical_Avg_Transaction; d3["hour"] = d3.time.dt.hour; d3["weekday"] = d3.time.dt.dayofweek
    X3 = d3.drop(columns=["Transaction_ID", "Customer_ID", "Timestamp", "time", "Fraud_Flag", "Device_ID", "amount_ratio"])
    _, _, te3 = whole_date_split(d3.time)
    art = joblib.load(G / "models" / "m3_fraud_model.joblib")
    cal = art["model"]; inner = cal.calibrated_classifiers_[0].estimator
    pipe = getattr(inner, "estimator", inner)
    prep, forest = pipe.named_steps["prep"], pipe.named_steps["clf"]
    rng = np.random.default_rng(42); sample = rng.choice(te3, size=600, replace=False)
    Xs = prep.transform(X3.iloc[sample])
    sv = shap.TreeExplainer(forest).shap_values(Xs)
    sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if np.ndim(sv) == 3 else sv)
    fn = prep.get_feature_names_out()
    s3 = pd.DataFrame(np.abs(sv), columns=[raw_feature(n, X3.columns) for n in fn]).T.groupby(level=0).sum().T.mean().sort_values(ascending=False)
    s3.rename("mean_abs_shap").to_csv(TB / "m3_shap.csv")
    F["m3"]["shap"] = [(k, float(v)) for k, v in s3.head(8).items()]
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    hbar(ax, list(s3.head(8).index), list(s3.head(8).values), [BLUE] * 8, fmt="{:.4f}")
    ax.set_xlabel("Mean |SHAP| (forest fraud probability), 600 test transactions"); ax.set_title("Fraud drivers (supervised forest)")
    save(fig, "m3_shap")
except Exception as exc:  # pragma: no cover - reported, never silently ignored
    F["m3"]["shap_error"] = repr(exc)
    print("M3 SHAP failed:", exc)

# =============================================================== MODULE 4
rk = pd.read_csv(OUT / "m4_customer_retention_rank.csv")
m4 = R["4"]
seg = rk.groupby("Segment").agg(customers=("Customer_ID", "size"), mean_churn=("Predicted_Churn", "mean"),
                                mean_clv=("Predicted_CLV", "mean"), top1000=("Contact_Top_1000", "sum")).reindex(
    ["Protect", "Priority retention", "Maintain", "Low-cost intervention"])
seg.to_csv(TB / "m4_segments.csv")
top = rk[rk.Contact_Top_1000]
F["m4"] = {"n": len(rk), "churn_rate": m4["observed_churn_rate"], "churn_model": m4["churn_model"], "gate": m4["churn_targeting_gate_passed"],
           "churn_val": m4["churn_validation"][m4["churn_model"]]["roc_auc"], "churn_test_auc": m4["churn_test"]["roc_auc"],
           "clv_selected": m4["clv_selected"], "clv_r2": m4["clv_test_r2"], "clv_mae": m4["clv_test_mae"],
           "clv_val": m4["clv_models_validation"], "segments": seg.round(4).to_dict("index"),
           "top_share_clv": float(top.Predicted_CLV.sum() / rk.Predicted_CLV.sum()),
           "top_min_clv": float(top.Predicted_CLV.min()), "top_mean_clv": float(top.Predicted_CLV.mean()), "all_mean_clv": float(rk.Predicted_CLV.mean()),
           "top_by_segment": top.Segment.value_counts().to_dict()}
cut_v = float(np.median(rk.Predicted_CLV)); cut_p = float(np.median(rk.Predicted_Churn))
fig, ax = plt.subplots(figsize=(6.6, 3.6))
other = rk[~rk.Contact_Top_1000]
ax.scatter(other.Predicted_Churn * 100, other.Predicted_CLV / 1e3, s=5, color=GRAY, alpha=0.55, label="Not contacted", linewidths=0)
ax.scatter(top.Predicted_Churn * 100, top.Predicted_CLV / 1e3, s=6, color=BLUE, alpha=0.8, label="Top-1,000 contact list", linewidths=0)
ax.axhline(rk.Predicted_CLV.quantile(.5) / 1e3, color=MUTED, linewidth=0.8, linestyle="--")
ax.axvline(rk.Predicted_Churn.quantile(.5) * 100, color=MUTED, linewidth=0.8, linestyle="--")
xm, ym = ax.get_xlim(), ax.get_ylim()
for tx_, ty_, lab in [(0.02, 0.97, "PROTECT"), (0.98, 0.97, "PRIORITY RETENTION"), (0.02, 0.03, "MAINTAIN"), (0.98, 0.03, "LOW-COST INTERVENTION")]:
    ax.text(tx_, ty_, lab, transform=ax.transAxes, ha="left" if tx_ < .5 else "right", va="top" if ty_ > .5 else "bottom",
            fontsize=8, color=INK2, fontweight="bold")
ax.set_xlabel("Predicted churn probability (%)"); ax.set_ylabel("Predicted CLV (thousand source units)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2); grid(ax, "both")
ax.set_title("2×2 prioritisation: the 1,000 contacts are the highest-CLV customers")
save(fig, "m4_segments")

# =============================================================== MODULE 5
fh = pd.read_csv(MK / "forecast_horizons.csv")
F["m5"] = {"core_selected": R["5"]["selected_model"], "core": {k: {kk: (None if vv is None else float(vv)) for kk, vv in v.items()} for k, v in R["5"]["test_by_model"].items()},
           "core_val": {k: {kk: (None if vv is None else float(vv)) for kk, vv in v.items()} for k, v in R["5"]["validation"].items()},
           "horizons": fh.round(5).values.tolist(), "horizon_cols": list(fh.columns),
           "ohlc_bad": R["5"]["quality"]["ohlc_inconsistent_rows"], "ohlc_frac": R["5"]["quality"]["ohlc_inconsistent_fraction"],
           "top5_net": R["5"]["top5_net_total_return"], "eq_net": R["5"]["equal15_net_total_return"]}
fh.to_csv(TB / "m5_horizons.csv", index=False)
piv = fh.pivot_table(index="Model", columns="Partition", values="Rank_IC")
ordm = ["5D relative Ridge", "5D regime Ridge", "10D relative Ridge", "10D regime Ridge", "20D relative Ridge", "20D regime Ridge"]
piv = piv.reindex(ordm)
fig, ax = plt.subplots(figsize=(7.2, 2.9))
x = np.arange(len(piv)); w = 0.38
ax.bar(x - w / 2, piv.validation, w, color=BLUE, label="Validation")
ax.bar(x + w / 2, piv.test, w, color=ORANGE, label="Test")
ax.axhline(0.03, color=MUTED, linestyle="--", linewidth=1); ax.text(len(piv) - 0.5, 0.031, "deployment gate IC > 0.03", ha="right", va="bottom", fontsize=8, color=INK2)
ax.axhline(0, color=AXIS, linewidth=0.8)
ax.set_xticks(x, [m.replace(" Ridge", "") for m in piv.index]); ax.set_ylabel("Mean daily rank IC"); ax.legend(loc="lower left", ncol=2); grid(ax)
ax.set_title("No forecast horizon ranks stocks out of sample")
save(fig, "m5_ic")

# signal audit (tools/signal_audit.py -> outputs/m5_signal_audit.json): in-sample vs out-of-sample IC
SA = json.load(open(OUT / "m5_signal_audit.json", encoding="utf-8"))
sag = pd.DataFrame(SA["models"]); band = SA["statistics"]["noise_band_2se"]
order_sa = ["Ridge", "Logistic (up/down)", "k-nearest neighbours", "Random forest", "Gradient boosting", "Neural network (MLP)"]
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), sharey=True, sharex=True)
for ax, fs in zip(axes, sag.feature_set.unique()):
    sub = sag[sag.feature_set == fs].set_index("model").reindex(order_sa); yy = np.arange(len(sub))
    ax.axvspan(-band, band, color="#ecebe5", zorder=0, linewidth=0)
    ax.axvline(0, color=AXIS, linewidth=0.8, zorder=1)
    ax.hlines(yy, sub.oos_ic, sub.in_sample_ic, color=GRAY, linewidth=1.4, zorder=2)
    ax.scatter(sub.in_sample_ic, yy, s=44, color=GRAY, edgecolor="white", linewidth=1.2, zorder=3)
    ax.scatter(sub.oos_ic, yy, s=44, color=BLUE, edgecolor="white", linewidth=1.2, zorder=4)
    for yi, v in zip(yy, sub.in_sample_ic):
        ax.text(v + 0.022, yi, f"{v:.2f}", va="center", fontsize=8, color=INK2)
    nice = "3 features (as submitted)" if "submitted" in fs else f"{sub.n_features.iloc[0]} engineered features"
    ax.set_title(nice, fontsize=9.5, fontweight="bold", color=INK, loc="left", pad=6)
    ax.set_yticks(yy, [m.replace(" (MLP)", "") for m in order_sa])
    ax.set_xlim(-0.12, 0.76); ax.set_xlabel("Rank IC  (0 = no skill)"); grid(ax, "x"); ax.tick_params(axis="y", length=0)
axes[0].set_ylim(len(order_sa) - 0.15, -0.5)          # shared y: set once; Ridge (simplest) on top, room under the last row
bl = SA["best_looking"]
r_mlp = sag[(sag.model == bl["model"]) & (sag.feature_set == bl["feature_set"])].iloc[0]
ax_b = axes[0] if "submitted" in bl["feature_set"] else axes[1]
ax_b.annotate(f"t = {bl['t_stat']:.1f} in one run; not repeatable", xy=(r_mlp.oos_ic, order_sa.index(bl["model"])), xytext=(0.17, len(order_sa) - 0.42),
              fontsize=7.8, color=INK2, va="center", arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.8, shrinkB=4))
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
fig.legend(handles=[Line2D([], [], marker="o", linestyle="", markersize=7, color=GRAY, label="Fit on training data"),
                    Line2D([], [], marker="o", linestyle="", markersize=7, color=BLUE, label="Unseen walk-forward periods"),
                    Patch(color="#ecebe5", label=f"Indistinguishable from luck (±{band:.3f})")],
           loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06), fontsize=8.5)
fig.suptitle("More features and flexible models fit the past, not the future", x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK)
fig.tight_layout(rect=(0, 0.06, 1, 0.98))
save(fig, "m5_signal_audit")
F["m5_audit"] = {"best_looking": bl, "band": band}

# =============================================================== MODULE 6
pc = pd.read_csv(MK / "portfolio_comparison.csv")
pt6 = pc[pc.Partition == "test"].drop_duplicates("Strategy").set_index("Strategy")
rows6 = [("Equal weight", "Equal weight (1/N) — recommended core", "Benchmark"),
         ("Markowitz (historical)", "Traditional Markowitz (historical mean)", "Benchmark"),
         ("ML-optimized", "ML-predicted-return portfolio (original)", "ML"),
         ("Validation-selected turnover + no-trade", "ML + cost controls (validation-selected)", "ML"),
         ("Min-variance + same turnover/shrinkage", "Min-variance + same controls (no forecast)", "Benchmark"),
         ("Historical mean + same turnover/shrinkage", "Historical mean + same controls (no ML)", "Benchmark"),
         ("Turnover + horizon/regime challenger", "20D regime ML + controls (best of test; exploratory)", "Exploratory")]
t6 = pd.DataFrame([{"strategy": lab, "role": role, "total_return": pt6.loc[k, "total_return"], "ann_return": pt6.loc[k, "annualized_net_return"],
                    "ann_vol": pt6.loc[k, "annualized_volatility"], "sharpe": pt6.loc[k, "sharpe_rf0"], "max_dd": pt6.loc[k, "max_drawdown"],
                    "var95": pt6.loc[k, "historical_var_95_daily"], "es95": pt6.loc[k, "historical_expected_shortfall_95_daily"]} for k, lab, role in rows6])
t6.to_csv(TB / "m6_strategies.csv", index=False)
F["m6"] = {"table": t6.round(5).to_dict("records"), "n_test_variants": int((pc.Partition == "test").sum()),
           "days": int(pt6.loc["Equal weight", "days"]), "interval_core": R["6"]["ml_minus_equal_annualized_mean_difference_95pct_block_interval"]}
dr = pd.read_csv(MK / "daily_returns.csv", parse_dates=["Date"])
fig, ax = plt.subplots(figsize=(7.4, 3.3))
series = [("Equal weight", "Equal weight (1/N)", BLUE, "-"), ("Markowitz (historical)", "Markowitz", ORANGE, "-"),
          ("Validation-selected turnover + no-trade", "ML + controls (validation-selected)", AQUA, "-"),
          ("Turnover + horizon/regime challenger", "20D regime ML (best of test)", MUTED, "--")]
ends = []
for col, lab, c, ls in series:
    curve = (1 + dr[col]).cumprod() - 1
    ax.plot(dr.Date, curve * 100, color=c, linestyle=ls, linewidth=2 if ls == "-" else 1.6, label=lab)
    ends.append([curve.iloc[-1] * 100, f"  {curve.iloc[-1]*100:.1f}%"])
ends.sort(key=lambda e: e[0])
for i in range(1, len(ends)):
    if ends[i][0] - ends[i - 1][0] < 1.4: ends[i][0] = ends[i - 1][0] + 1.4
for yv, t in ends: ax.text(dr.Date.iloc[-1], yv, t, va="center", fontsize=8.5, color=INK)
ax.axhline(0, color=AXIS, linewidth=0.8); ax.set_ylabel("Cumulative net return (%)"); grid(ax)
ax.legend(loc="upper left", fontsize=8.5); ax.set_title("Test period, net of 10 bps costs (290 sessions)")
ax.set_xlim(dr.Date.iloc[0], dr.Date.iloc[-1] + pd.Timedelta(days=40))
save(fig, "m6_curves")
fig, ax = plt.subplots(figsize=(6.4, 2.9))
sub = t6.iloc[[0, 4, 3, 5, 1, 2]]
hbar(ax, ["Equal weight (1/N)", "Min-variance + controls", "ML + controls (val.-selected)", "Historical mean + controls", "Markowitz", "Original ML optimiser"],
     list(sub.sharpe), [BLUE, GRAY, GRAY, GRAY, GRAY, GRAY], fmt="{:.2f}")
ax.set_xlabel("Test Sharpe ratio (rf = 0)"); ax.set_title("Equal weight has the best risk-adjusted return")
save(fig, "m6_sharpe")

# =============================================================== MODULE 7 (HFT)
cc = pd.read_csv(HF / "classification_comparison.csv"); pcm = pd.read_csv(HF / "per_class_metrics.csv")
rf7 = pd.read_csv(HF / "return_forecast_comparison.csv"); st7 = pd.read_csv(HF / "policy_stress_comparison.csv")
cct = cc[cc.split == "test"].set_index("model")
F["m7"] = {"classes": R["9"]["class_rates"], "rows": R["9"]["rows"], "days": R["9"]["trading_days"], "splits": R["9"]["splits"],
           "cls": cct[["accuracy", "macro_f1", "balanced_accuracy", "flat_recall"]].round(4).to_dict("index"),
           "per_class": pcm[(pcm.model == "WeightedLogistic_raw") & (pcm.split == "test")][["class", "precision", "recall", "f1-score", "support"]].round(4).values.tolist(),
           "reg": rf7[rf7.split == "test"].set_index("model")[["MAE_bps", "RMSE_bps", "direction_accuracy"]].round(4).to_dict("index"),
           "stress": st7[["policy", "scenario", "signals", "coverage", "mean_net_bps_per_signal", "positive_days", "days"]].round(4).values.tolist(),
           "minute_only": R["9"]["data_checks"]["minute_precision_only"]}
fig, ax = plt.subplots(figsize=(6.8, 2.9))
sc = ["base", "moderate", "adverse", "severe"]; x = np.arange(4); w = 0.38
for i, (pol_, lab, c) in enumerate([("Legacy_logistic_0.60", "Original logistic rule", GRAY), ("Enhanced_selected", "Enhanced selective signal", BLUE)]):
    vv = [st7[(st7.policy == pol_) & (st7.scenario == s_)].mean_net_bps_per_signal.iloc[0] for s_ in sc]
    ax.bar(x + (i - .5) * w, vv, w, color=c, label=lab)
    for xi, v_ in zip(x, vv): ax.text(xi + (i - .5) * w, v_ + (0.12 if v_ >= 0 else -0.12), f"{v_:+.2f}", ha="center", va="bottom" if v_ >= 0 else "top", fontsize=8, color=INK)
ax.axhline(0, color=INK2, linewidth=0.8); ax.set_xticks(x, ["Base", "Moderate", "Adverse", "Severe"]); ax.set_ylim(-4.8, 3.2)
ax.set_ylabel("Net bps per signal"); ax.legend(loc="lower left"); grid(ax); ax.set_xlabel("Execution-cost scenario")
ax.set_title("HFT edge survives moderate costs, not adverse ones")
save(fig, "m7_stress")

# =============================================================== MODULE 8
pm = pd.read_csv(CR / "m8_pricing_model_comparison.csv"); put = pd.read_csv(CR / "m8_protective_put_stress.csv")
F["m8"] = {"pricing": pm.round(4).values.tolist(), "pricing_cols": list(pm.columns), "bs_recompute_mae": R["10"]["provided_bs_recomputed_mae"],
           "outside_bounds": R["10"]["market_quotes_outside_bs_bounds"], "outside_bounds_test": R["10"]["market_quotes_outside_bs_bounds_test"],
           "hedge": R["10"]["hedge_example"], "put": put.round(2).values.tolist(), "put_cols": list(put.columns)}
pv = pm[pm.split == "validation"].set_index("model").mae
labs8 = ["Black-Scholes", "Existing Ridge residual", "Relative residual robust boosting", "Existing RF residual", "Relative residual Ridge", "Implied-volatility adjustment"]
fig, ax = plt.subplots(figsize=(6.4, 2.8))
hbar(ax, ["Black-Scholes (selected)", "Ridge residual", "Robust boosting residual", "Random-forest residual", "Relative Ridge residual", "Implied-vol adjustment"],
     [pv[l] for l in labs8], [BLUE] + [GRAY] * 5, fmt="{:.3f}")
ax.set_xlim(0, 8.3); ax.set_xlabel("Validation MAE (price units; lower is better)"); ax.set_title("No ML pricer beats Black-Scholes")
save(fig, "m8_pricing")
pp = put[(put.vol_shock_abs == 0) & (put.elapsed_calendar_days == 0)].sort_values("spot_shock")
fig, ax = plt.subplots(figsize=(6.4, 2.8))
ax.plot(pp.spot_shock * 100, pp.stock_pnl_source_units / 1e3, color=GRAY, linewidth=2, marker="o", markersize=5, label="Unhedged 100 shares")
ax.plot(pp.spot_shock * 100, pp.protective_put_pnl_source_units / 1e3, color=BLUE, linewidth=2, marker="o", markersize=5, label="With 100 protective puts")
ax.axhline(0, color=AXIS, linewidth=0.8); ax.axvline(0, color=AXIS, linewidth=0.8)
ax.set_xlabel("Underlying (TITAN) spot shock (%)"); ax.set_ylabel("P&L (thousand price units)"); ax.legend(loc="upper left"); grid(ax)
ax.set_title("Protective put roughly halves the −20% loss, at a cost in upside")
save(fig, "m8_put")

# =============================================================== MODULE 9 + liquidity evidence
alloc = pd.read_csv(G / "Proposed_Staged_Board_Allocation_INR_crore.csv")
F["m9"] = {"alloc": alloc[["Capital_bucket", "INR_crore", "Conditional_initial_stage_cap_INR_crore", "Remaining_reserved_INR_crore", "Release_Status"]].values.tolist(),
           "stage_total": float(alloc.Conditional_initial_stage_cap_INR_crore.sum()), "reserved_total": float(alloc.Remaining_reserved_INR_crore.sum())}
F["liq"] = {k: R["7"][k] for k in ["selected_model", "test_mae", "test_naive_last_gap_mae", "gap_95th_percentile_source_units",
                                   "stressed_gap_p95_source_units", "buffer_coverage_min_under_stress", "stress_exceedances"]}
F["liq"]["scenarios"] = pd.read_csv(OUT / "m7_stress_scenarios.csv").round(3).values.tolist()
lab9 = [a.replace("HFT research and conditional trading", "HFT capability").replace("Digital banking / fraud", "Digital banking / fraud") for a in alloc.Capital_bucket]
o9 = np.argsort(-alloc.INR_crore.values)
fig, ax = plt.subplots(figsize=(7.2, 3.3))
y = np.arange(len(alloc))
st_ = alloc.Conditional_initial_stage_cap_INR_crore.values[o9]; rs_ = alloc.Remaining_reserved_INR_crore.values[o9]
ax.barh(y, st_, color=BLUE, height=0.62, label="First-stage release cap")
ax.barh(y, rs_, left=st_ + 1.5, color=LIGHTBLUE, height=0.62, label="Budgeted, released on evidence gates")
for yi, tot, s_ in zip(y, alloc.INR_crore.values[o9], st_):
    ax.text(tot + 4, yi, f"₹{tot:,.0f} cr" + (f"  (stage {s_:g})" if s_ > 0 else ""), va="center", fontsize=8.5, color=INK)
ax.set_yticks(y, [lab9[i] for i in o9]); ax.invert_yaxis(); ax.set_xlim(0, 340)
ax.set_xlabel("₹ crore (total ₹1,000 cr)"); ax.legend(loc="lower right"); grid(ax, "x")
ax.set_title("₹1,000 crore plan: budget envelopes and first-stage caps")
save(fig, "m9_alloc")

json.dump(F, open(HERE / "facts.json", "w", encoding="utf-8"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("charts:", sorted(p.name for p in CH.glob("*.png")))
print("M1 challenger val AUC", round(F["m1"]["challenger_val_auc"], 3), "top", F["m1"]["shap_top"][:3])
print("M3 shap", F["m3"].get("shap", F["m3"].get("shap_error"))[:4] if F["m3"].get("shap") else F["m3"].get("shap_error"))
