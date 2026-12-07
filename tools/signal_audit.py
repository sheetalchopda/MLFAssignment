"""Module 5 signal audit: is the failure of ML stock-picking a model problem or a data problem?

Usage (from GroupX_Code):  python tools/signal_audit.py  [root]       (~10 minutes)
Writes outputs/m5_signal_audit.json (all statistics) and outputs/m5_signal_audit.csv (model grid).

Part A  Properties of the price data itself (full history; descriptive, no model selection).
Part B  6 algorithms x 2 feature sets (3 features as submitted, 39 engineered features) with
        purged expanding-window walk-forward CV on the TRAIN + VALIDATION window only
        (feature dates <= 2025-07-09, the core pipeline's validation end). The test window is
        never read by the models, so this audit cannot leak test information into any decision.
Part C  Robustness of any apparent winner: 10 random seeds, 4 alternative time splits and a
        20-run placebo in which future returns are shuffled across stocks within each date.

Target = Close(t+6)/Close(t+1) - 1, demeaned across stocks per date (as in the core pipeline:
features at the close of t, execute at the close of t+1, hold to t+6). Skill is measured by the
per-date Spearman rank IC on non-overlapping 6-session periods. Seed 42 throughout.
"""
from __future__ import annotations
import json, os, sys, warnings
from pathlib import Path
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
SEED, HOLD, DEV_END = 42, 6, pd.Timestamp("2025-07-09")
N_INIT, N_FOLDS = 400, 5

df = pd.read_csv(ROOT / "data" / "nova_market_data.csv", parse_dates=["Date"]).sort_values(["Ticker", "Date"]).reset_index(drop=True)
g = df.groupby("Ticker")
df["ret_c"] = g["Close"].pct_change()

# ================================================================ PART A: the data
R = df.pivot(index="Date", columns="Ticker", values="ret_c").dropna()
C = R.corr().values; iu = np.triu_indices_from(C, 1)
sec = df.drop_duplicates("Ticker").set_index("Ticker")["Sector"]
same = [C[i, j] for i, j in zip(*iu) if sec[R.columns[i]] == sec[R.columns[j]]]
acs = []
for t in R.columns:
    x = R[t].values - R[t].mean()
    acs.append([float(np.dot(x[:-k], x[k:]) / np.dot(x, x)) for k in range(1, 11)])
acs = np.array(acs)
vr = {q: float(np.mean([R[t].rolling(q).sum().dropna().var() / (q * R[t].var()) for t in R.columns])) for q in (5, 20)}
MACRO = ["Market_Return", "VIX", "Interest_Rate", "GDP_Growth"]
nxt = g["ret_c"].shift(-1)
macro_next = {}
for c in MACRO:
    m = df[c].notna() & nxt.notna()
    macro_next[c] = float(df.loc[m, c].corr(nxt[m]))
ok = df["ret_c"].notna()
A = {
    "stocks": int(R.shape[1]), "sessions": int(R.shape[0]),
    "provided_return_vs_close_corr": float(df.loc[ok, "Return"].corr(df.loc[ok, "ret_c"])),
    "avg_pairwise_corr": float(C[iu].mean()), "same_sector_corr": float(np.mean(same)), "same_sector_pairs": len(same),
    "autocorr_lags_1_5_avg": acs.mean(0)[:5].round(5).tolist(),
    "autocorr_lags_1_10_range": [float(acs.mean(0).min()), float(acs.mean(0).max())],
    "autocorr_noise_band_95": float(1.96 / np.sqrt(R.shape[0])),
    "variance_ratio_5": vr[5], "variance_ratio_20": vr[20],
    "macro_distinct_values_per_date_median": {c: int(v) for c, v in df.groupby("Date")[MACRO].nunique().median().items()},
    "macro_corr_next_day_return": macro_next,
    "market_return_corr_same_row_return": float(df["Market_Return"].corr(df["ret_c"])),
    "market_return_corr_equal_weight_market": float(df["Market_Return"].corr(df["Date"].map(R.mean(1)))),
}

# ================================================================ features (past Close/Volume only)
r1 = df["ret_c"]; tk = df["Ticker"]
roll = lambda s, w, f: s.groupby(tk).transform(lambda z: getattr(z.rolling(w), f)())
F = pd.DataFrame(index=df.index)
F["ret_1"] = r1
F["mom_20"] = g["Close"].pct_change(20)
F["vol_20"] = roll(r1, 20, "std")
SMALL = list(F.columns)                                   # what the submitted core pipeline uses
for k in range(2, 11):
    F[f"ret_lag{k}"] = g["ret_c"].shift(k - 1)
for w in (5, 10, 60, 120):
    F[f"mom_{w}"] = g["Close"].pct_change(w)
F["mom_120_skip20"] = g["Close"].shift(20) / g["Close"].shift(120) - 1
for w in (5, 60):
    F[f"vol_{w}"] = roll(r1, w, "std")
F["vol_ratio_5_60"] = F["vol_5"] / F["vol_60"]
up, dn = r1.clip(lower=0), (-r1).clip(lower=0)
F["rsi_14"] = roll(up, 14, "mean") / (roll(up, 14, "mean") + roll(dn, 14, "mean") + 1e-12)
for w in (20, 120):
    F[f"dist_hi_{w}"] = df["Close"] / roll(df["Close"], w, "max") - 1
    F[f"dist_lo_{w}"] = df["Close"] / roll(df["Close"], w, "min") - 1
F["ma_5_20"] = roll(df["Close"], 5, "mean") / roll(df["Close"], 20, "mean") - 1
F["ma_20_60"] = roll(df["Close"], 20, "mean") / roll(df["Close"], 60, "mean") - 1
lv = np.log(df["Volume"])
F["volu_z20"] = (lv - roll(lv, 20, "mean")) / roll(lv, 20, "std")
F["volu_chg5"] = lv.groupby(tk).diff(5)
F["skew_20"] = roll(r1, 20, "skew")
F["max_ret_20"] = roll(r1, 20, "max")
F["dow"] = df["Date"].dt.dayofweek
for col in ["ret_1", "mom_5", "mom_20", "mom_60", "vol_20", "volu_z20"]:
    F[f"xs_{col}"] = F[col] - F.groupby(df["Date"])[col].transform("mean")
F["sec_mom_20"] = F.groupby([df["Date"], df["Sector"]])["mom_20"].transform("mean") - F.groupby(df["Date"])["mom_20"].transform("mean")
BIG = list(F.columns)

y = g["Close"].shift(-HOLD) / g["Close"].shift(-1) - 1
y = y - y.groupby(df["Date"]).transform("mean")
D = pd.concat([df[["Ticker", "Date"]], F, y.rename("y")], axis=1)
D = D[D["Date"] <= DEV_END].dropna().reset_index(drop=True)
DATES = np.sort(D["Date"].unique())

MODELS = {
    "Ridge": lambda s: make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
    "Random forest": lambda s: RandomForestRegressor(n_estimators=300, min_samples_leaf=50, max_features=0.5, n_jobs=-1, random_state=s),
    "Gradient boosting": lambda s: HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=100, random_state=s),
    "k-nearest neighbours": lambda s: make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=200)),
    "Neural network (MLP)": lambda s: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-2, max_iter=300, early_stopping=True, random_state=s)),
    "Logistic (up/down)": lambda s: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=500)),
}


def date_ic(P):
    return P.groupby("Date").apply(lambda d: stats.spearmanr(d["p"], d["y"])[0]).dropna()


def walk_forward(data, feats, name, seed=SEED, n_init=N_INIT, n_folds=N_FOLDS):
    """Expanding-window walk-forward with a HOLD-session purge; returns OOS IC stats and last-fold in-sample IC."""
    blk = (len(DATES) - n_init) // n_folds; preds = []; ic_in = np.nan
    for f in range(n_folds):
        te_d = DATES[n_init + f * blk: n_init + (f + 1) * blk]; tr_d = DATES[: n_init + f * blk - HOLD]
        tr, te = data[data["Date"].isin(tr_d)], data[data["Date"].isin(te_d)]
        m = MODELS[name](seed)
        if name.startswith("Logistic"):
            m.fit(tr[feats], (tr["y"] > 0).astype(int)); p, pin = m.predict_proba(te[feats])[:, 1], m.predict_proba(tr[feats])[:, 1]
        else:
            m.fit(tr[feats], tr["y"]); p, pin = m.predict(te[feats]), m.predict(tr[feats])
        preds.append(te.assign(p=p))
        if f == n_folds - 1:
            ic_in = float(date_ic(tr.assign(p=pin)).mean())
    P = pd.concat(preds)
    ic = date_ic(P).iloc[::HOLD]                                      # non-overlapping holding periods
    top = P.groupby("Date").apply(lambda d: d.nlargest(5, "p")["y"].mean()).iloc[::HOLD]
    return {"in_sample_ic": ic_in, "oos_ic": float(ic.mean()), "t_stat": float(ic.mean() / ic.std(ddof=1) * np.sqrt(len(ic))),
            "top5_excess_bps_per_period": float(top.mean() * 1e4), "periods": int(len(ic))}


# ================================================================ PART B: algorithms x features
rows = []
for fs, feats in [("3 features (as submitted)", SMALL), (f"{len(BIG)} features", BIG)]:
    for name in MODELS:
        r = walk_forward(D, feats, name); rows.append({"feature_set": fs, "n_features": len(feats), "model": name, **r})
        print(f"{fs:28s} {name:22s} in-sample IC {r['in_sample_ic']:+.3f} | OOS IC {r['oos_ic']:+.4f} t={r['t_stat']:+.2f}")
grid = pd.DataFrame(rows)
best = grid.loc[grid["t_stat"].abs().idxmax()]

# ================================================================ PART C: robustness of the best-looking combination
bfeats = BIG if best["n_features"] == len(BIG) else SMALL
seeds = [{"seed": s, **{k: v for k, v in walk_forward(D, bfeats, best["model"], seed=s).items() if k in ("oos_ic", "t_stat")}} for s in range(10)]
splits = [{"initial_train_sessions": ni, "folds": nf, **{k: v for k, v in walk_forward(D, bfeats, best["model"], n_init=ni, n_folds=nf).items() if k in ("oos_ic", "t_stat")}}
          for ni, nf in [(300, 6), (350, 8), (500, 4), (600, 3)]]
rng = np.random.default_rng(SEED); placebo = []
for _ in range(20):
    Dp = D.copy(); Dp["y"] = Dp.groupby("Date")["y"].transform(lambda s: rng.permutation(s.values))
    placebo.append(walk_forward(Dp, bfeats, best["model"])["t_stat"])
placebo = np.array(placebo)

n = int(grid["periods"].iloc[0]); n_full = A["sessions"] // HOLD
se = float(np.sqrt(1 / (A["stocks"] - 1)) / np.sqrt(n))
p_two = 2 * (1 - stats.norm.cdf(2))
res = {
    "description": "Module 5 signal audit (tools/signal_audit.py). Models use train+validation dates only; test window untouched.",
    "window": {"first_feature_date": str(pd.Timestamp(DATES[0]).date()), "last_feature_date": str(pd.Timestamp(DATES[-1]).date()),
               "sessions": int(len(DATES)), "rows": int(len(D)), "walk_forward": f"expanding, {N_INIT} initial sessions, {N_FOLDS} folds, {HOLD}-session purge"},
    "features": {"small": SMALL, "big": BIG},
    "data_checks": A,
    "models": grid.to_dict("records"),
    "best_looking": {"model": best["model"], "feature_set": best["feature_set"], "oos_ic": float(best["oos_ic"]), "t_stat": float(best["t_stat"])},
    "robustness": {
        "seeds": seeds, "seed_mean_ic": float(np.mean([s["oos_ic"] for s in seeds])),
        "seed_t_range": [float(min(s["t_stat"] for s in seeds)), float(max(s["t_stat"] for s in seeds))],
        "seeds_t_above_2": int(sum(s["t_stat"] > 2 for s in seeds)),
        "splits": splits, "split_t_range": [float(min(s["t_stat"] for s in splits)), float(max(s["t_stat"] for s in splits))],
        "placebo_t": placebo.round(4).tolist(), "placebo_t_sd": float(placebo.std()), "placebo_t_max_abs": float(np.abs(placebo).max()),
        "placebo_share_abs_t_above_2": float((np.abs(placebo) > 2).mean()),
    },
    "statistics": {
        "independent_periods": n, "ic_standard_error_no_skill": se, "noise_band_2se": 2 * se,
        "combinations_tested": int(len(grid)), "combinations_abs_t_above_2": int((grid["t_stat"].abs() > 2).sum()),
        "prob_at_least_one_abs_t_above_2_by_luck": float(1 - (1 - p_two) ** len(grid)),
        "full_history_periods": int(n_full),
        "min_detectable_ic_full_history_80pct_power": float((1.96 + 0.84) * np.sqrt(1 / (A["stocks"] - 1)) / np.sqrt(n_full)),
    },
}
OUT.mkdir(exist_ok=True)
grid.to_csv(OUT / "m5_signal_audit.csv", index=False)
json.dump(res, open(OUT / "m5_signal_audit.json", "w", encoding="utf-8"), indent=1)
print(f"best-looking: {best['model']} / {best['feature_set']} t={best['t_stat']:+.2f}; seeds mean IC {res['robustness']['seed_mean_ic']:+.4f}, "
      f"seeds t>2: {res['robustness']['seeds_t_above_2']}/10; placebo t sd {res['robustness']['placebo_t_sd']:.2f}")
print("wrote", OUT / "m5_signal_audit.json", "and", OUT / "m5_signal_audit.csv")
