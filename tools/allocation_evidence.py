"""Module 9 evidence table: link each Board envelope to its module output and
translate the first-stage cap into an illustrative downside in INR crore.

Does NOT change the allocation. Reads the submitted ledger
(Proposed_Staged_Board_Allocation_INR_crore.csv) and module outputs only.
Run from the extracted GroupX_Code folder:  python tools/allocation_evidence.py
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
RX = ROOT / "Research_Extensions"
sys.path.insert(0, str(ROOT / "src"))
from ml_utils import ecl_values  # noqa: E402

R = json.loads((OUT / "results.json").read_text(encoding="utf-8"))["modules"]
alloc = pd.read_csv(ROOT / "Proposed_Staged_Board_Allocation_INR_crore.csv").set_index("Capital_bucket")
stage = alloc.Conditional_initial_stage_cap_INR_crore

# --- credit: approve-tier ECL/EAD at base (70%) and stressed (50%) collateral recovery, by segment
loans = pd.read_csv(ROOT / "data" / "nova_loans.csv")
dec = pd.read_csv(OUT / "m2_loan_decisions.csv").rename(columns={"Loan_ID_proxy_Customer_ID": "Customer_ID"})
d = dec.merge(loans[["Customer_ID", "Collateral_Value"]], on="Customer_ID")
_, ecl50 = ecl_values(d.Predicted_PD.to_numpy(), d.Loan_Amount, d.Collateral_Value, .5)
d["ECL50"] = np.asarray(ecl50)
credit = {}
for seg in ["Corporate", "Retail"]:
    a = d[(d.Decision == "Approve") & (d.Customer_Type == seg)]
    credit[seg] = {"approve_loans": int(len(a)), "mean_pd": float(a.Predicted_PD.mean()), "observed_default": float(a.Observed_Default.mean()),
                   "ecl_rate_base": float(a.ECL.sum() / a.EAD.sum()), "ecl_rate_stress": float(a.ECL50.sum() / a.EAD.sum())}

# --- equity: equal-weight core risk per crore (test window, net of 10 bps)
pc = pd.read_csv(RX / "Market_Forecasting_and_Portfolio" / "outputs" / "portfolio_comparison.csv")
ew = pc[(pc.Partition == "test") & (pc.Strategy == "Equal weight")].iloc[0]
mk = pc[(pc.Partition == "test") & (pc.Strategy == "Markowitz (historical)")].iloc[0]

# --- fraud, retention, hedge, HFT
m3 = R["3"]; save_frac = (m3["never_flag_cost_inr"] - m3["holdout_cost_inr"]) / m3["never_flag_cost_inr"]
put = pd.read_csv(RX / "Calculated_Risk_Modules_1_4_8" / "outputs" / "m8_protective_put_stress.csv")
p20 = put[(put.spot_shock == -0.20) & (put.vol_shock_abs == 0) & (put.elapsed_calendar_days == 0)].iloc[0]
spot = abs(p20.stock_pnl_source_units) / 0.20 / p20.shares
premium_pct = p20.initial_theoretical_premium / (spot * p20.shares)
loss_cut = 1 - abs(p20.protective_put_pnl_source_units) / abs(p20.stock_pnl_source_units)
hft = pd.read_csv(RX / "HFT_Advanced" / "outputs" / "policy_stress_comparison.csv")
hft_e = hft[hft.policy == "Enhanced_selected"].set_index("scenario").mean_net_bps_per_signal
ctrl = pd.read_csv(RX / "HFT_Advanced" / "outputs" / "proposed_pilot_controls.csv").set_index("proposed_control")
pilot_halt_cr = float(ctrl.loc["Pilot peak-to-trough loss halt", "limit"]) / 1e7

rows = []
def add(bucket, evidence, metric, risk_basis, exp_loss, stress_loss, gate_status):
    rows.append({"Envelope": bucket, "Budget_cr": float(alloc.loc[bucket, "INR_crore"]), "Stage_cap_cr": float(stage[bucket]),
                 "ML_evidence": evidence, "Financial_metric": metric, "Downside_basis": risk_basis,
                 "Stage_expected_loss_cr": round(exp_loss, 3), "Stage_stress_loss_cr": round(stress_loss, 3), "Model_gate": gate_status})

c, r = credit["Corporate"], credit["Retail"]
add("Corporate lending", f"Calibrated logistic PD, test AUC {R['2']['test']['roc_auc']:.3f}; bands match observed default",
    f"Approve tier: PD {c['mean_pd']:.1%}, observed default {c['observed_default']:.1%}, ECL/EAD {c['ecl_rate_base']:.1%}",
    "Stage cap × approve-tier ECL/EAD (70% vs 50% collateral recovery)", stage["Corporate lending"] * c["ecl_rate_base"], stage["Corporate lending"] * c["ecl_rate_stress"], "Passed (validation Brier)")
add("Retail lending", "Same PD model; retail approve tier",
    f"Approve tier: PD {r['mean_pd']:.1%}, observed default {r['observed_default']:.1%}, ECL/EAD {r['ecl_rate_base']:.1%}",
    "Stage cap × approve-tier ECL/EAD (70% vs 50% recovery)", stage["Retail lending"] * r["ecl_rate_base"], stage["Retail lending"] * r["ecl_rate_stress"], "Passed (validation Brier)")
add("Digital banking / fraud", f"Cost-thresholded supervised model, test AUC {m3['test_at_selected_threshold']['roc_auc']:.3f}; beats Isolation Forest",
    f"Cuts brief-defined fraud cost by {save_frac:.0%} vs no alerts (₹{(m3['never_flag_cost_inr']-m3['holdout_cost_inr'])/1e5:.2f} lakh per 5,981 txns)",
    "Programme spend at risk if savings fail to materialise", 0.0, stage["Digital banking / fraud"], "Passed (validation cost)")
add("Wealth / retention", f"Churn test AUC {R['4']['churn_test']['roc_auc']:.3f} (gate failed); CLV R² {R['4']['clv_test_r2']:.4f}",
    "Top-1,000 by CLV hold 41.7% of portfolio CLV; break-even uplift ≈1.1 pp", "Experiment spend (fully at risk)", stage["Wealth / retention"], stage["Wealth / retention"], "Failed (churn) / passed (CLV)")
add("Equity investments", "No forecast passes rank-IC gate; 1/N wins on Sharpe",
    f"1/N: {ew.total_return:.1%} net, Sharpe {ew.sharpe_rf0:.2f}, daily VaR95 {ew.historical_var_95_daily:.2%}",
    "Stage × 1/N max drawdown; stress = Markowitz drawdown", stage["Equity investments"] * abs(ew.max_drawdown), stage["Equity investments"] * abs(mk.max_drawdown), "Failed (ML) — 1/N core")
add("Liquidity reserve", f"Gap forecast: median baseline wins (MAE {R['7']['test_mae']:.0f} vs persistence {R['7']['test_naive_last_gap_mae']:.0f})",
    f"Buffer covers stressed 95th-pct gap {R['7']['buffer_coverage_min_under_stress']:.1f}×; 0 breaches in 4 scenarios", "Held as reserve — no market risk taken", 0.0, 0.0, "Baseline selected")
add("Derivatives hedging", f"Black-Scholes beats 5 ML pricers (test MAE {R['10']['test']['mae']:.2f})",
    f"Protective put cuts −20% shock loss by {loss_cut:.0%} for premium ≈{premium_pct:.1%} of position", "Premium is the maximum loss of a long put", 0.0, stage["Derivatives hedging"], "BS benchmark retained")
add("HFT research and conditional trading", "Weighted logistic macro-F1 0.496 vs prior 0.197",
    f"Net edge {hft_e['base']:+.2f} / {hft_e['moderate']:+.2f} / {hft_e['adverse']:+.2f} bps per signal (base / moderate / adverse)",
    "₹1 cr data spend + pilot peak-to-trough halt", 1.0, 1.0 + pilot_halt_cr, "Research only — no live fills")
ev = pd.DataFrame(rows)
ev.to_csv(OUT / "m9_allocation_evidence.csv", index=False)
summary = {"credit": credit, "equity_ew": {"total_return": float(ew.total_return), "sharpe": float(ew.sharpe_rf0), "var95": float(ew.historical_var_95_daily), "max_dd": float(ew.max_drawdown)},
           "fraud_cost_reduction": float(save_frac), "put_loss_cut": float(loss_cut), "put_premium_pct": float(premium_pct),
           "stage_total_cr": float(stage.sum()), "stage_expected_loss_cr": float(ev.Stage_expected_loss_cr.sum()), "stage_stress_loss_cr": float(ev.Stage_stress_loss_cr.sum())}
(OUT / "m9_allocation_evidence.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
print(ev[["Envelope", "Budget_cr", "Stage_cap_cr", "Stage_expected_loss_cr", "Stage_stress_loss_cr", "Model_gate"]].to_string(index=False))
print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in summary.items() if k != "credit"}, summary["credit"])
