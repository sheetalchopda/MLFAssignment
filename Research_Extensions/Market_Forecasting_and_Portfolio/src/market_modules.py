"""Reviewed market and treasury modules.

The functions accept the master module as ``c`` to share configured paths,
preprocessing, seed and the results store without maintaining a second global
configuration. Pure helpers make timing and accounting assumptions testable.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq, minimize
from scipy.stats import spearmanr
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline


def regression_metrics(y: Any, prediction: Any) -> dict[str, float]:
    y, prediction = np.asarray(y, float), np.asarray(prediction, float)
    return {"mae": float(mean_absolute_error(y, prediction)),
            "rmse": float(np.sqrt(mean_squared_error(y, prediction))),
            "r2": float(r2_score(y, prediction))}


def rank_information_coefficient(frame: pd.DataFrame, prediction: str) -> float | None:
    """Average daily cross-sectional Spearman correlation.

    Constant forecasts do not rank securities; their IC is undefined, not zero.
    """
    values = []
    for _, group in frame.groupby("Date", sort=True):
        pairs = group[[prediction, "future_5d"]].dropna()
        if len(pairs) >= 3 and pairs[prediction].nunique() > 1 and pairs.future_5d.nunique() > 1:
            values.append(float(spearmanr(pairs[prediction], pairs.future_5d).statistic))
    return float(np.mean(values)) if values else None


def delayed_forward_return(close: pd.Series, holding_sessions: int = 5,
                           execution_delay: int = 1) -> pd.Series:
    """At signal close t, trade t+delay close and exit after holding_sessions."""
    if holding_sessions < 1 or execution_delay < 1:
        raise ValueError("At least one holding session and one execution-delay session are required")
    return close.shift(-(holding_sessions + execution_delay)) / close.shift(-execution_delay) - 1


def purge_split_dates(dates: np.ndarray, train_fraction: float = .65,
                      validation_end_fraction: float = .80,
                      label_end_offset: int = 6) -> dict[str, np.ndarray]:
    """Purge rows whose label end reaches the next split's first feature date."""
    n = len(dates)
    a, b = int(n * train_fraction), int(n * validation_end_fraction)
    if a <= label_end_offset or b - a <= label_end_offset or n - b <= label_end_offset:
        raise ValueError("Not enough dates for three purged partitions")
    return {"train": np.asarray(dates[:a-label_end_offset]),
            "validation": np.asarray(dates[a:b-label_end_offset]),
            "test": np.asarray(dates[b:n-label_end_offset]),
            "validation_boundary": np.asarray([dates[a]]),
            "test_boundary": np.asarray([dates[b]])}


def solve_weights(mu: np.ndarray, covariance: np.ndarray, cap: float = .35,
                  risk_aversion: float = 4.0) -> tuple[np.ndarray, str]:
    """Constrained mean-variance weights; validate numerical solver output."""
    mu, covariance = np.asarray(mu, float), np.asarray(covariance, float)
    n = len(mu)
    if n < 1 or covariance.shape != (n, n):
        raise ValueError("Expected a mean vector and matching square covariance")
    if not np.isfinite(mu).all() or not np.isfinite(covariance).all():
        raise ValueError("Non-finite portfolio inputs")
    if cap <= 0 or cap > 1 or n * cap < 1 - 1e-10 or risk_aversion < 0:
        raise ValueError("Infeasible portfolio cap or risk-aversion parameter")
    covariance = (covariance + covariance.T) / 2
    smallest = float(np.linalg.eigvalsh(covariance).min())
    if smallest < 0:
        covariance += np.eye(n) * (-smallest + 1e-10)
    equal = np.full(n, 1 / n)
    objective = lambda w: -float(mu @ w) + risk_aversion * float(w @ covariance @ w)
    gradient = lambda w: -mu + 2 * risk_aversion * covariance @ w
    fitted = minimize(objective, equal, jac=gradient, method="SLSQP",
                      bounds=[(0., cap)] * n,
                      constraints=[{"type": "eq", "fun": lambda w: float(w.sum() - 1),
                                    "jac": lambda w: np.ones_like(w)}],
                      options={"maxiter": 200, "ftol": 1e-11})
    valid = (fitted.success and np.isfinite(fitted.x).all()
             and abs(float(fitted.x.sum())-1) < 1e-7
             and fitted.x.min() >= -1e-8 and fitted.x.max() <= cap + 1e-8)
    if not valid:
        return equal, "equal-weight fallback: optimizer failed feasibility checks"
    # Re-normalization corrects floating-point epsilon only, not a failed solve.
    weights = np.clip(fitted.x, 0, cap)
    weights /= weights.sum()
    if weights.max() > cap + 1e-7:
        return equal, "equal-weight fallback: normalization violated cap"
    return weights, "optimizer feasible"


def rebalance_after_cost(pretrade_weights: np.ndarray, target_weights: np.ndarray,
                         cost_rate: float) -> tuple[float, float]:
    """Solve the self-financing rebalance including cost on actual traded dollars.

    Inputs are risky-asset weights as a fraction of NAV before trading. The first
    portfolio may be all cash (pretrade weights all zero). The target sums to one
    as a fraction of post-cost NAV. If alpha is NAV after / NAV before, solve
    alpha + cost_rate * sum(abs(alpha * target - pretrade)) = 1.
    Returned turnover is gross buy-plus-sell notional divided by pre-cost NAV;
    it is NOT half-turnover, and buys and sells are each charged once.
    """
    a, w = np.asarray(pretrade_weights, float), np.asarray(target_weights, float)
    if a.shape != w.shape or not np.isfinite(a).all() or not np.isfinite(w).all():
        raise ValueError("Mismatched or invalid weights")
    if a.min() < -1e-9 or a.sum() > 1 + 1e-8 or w.min() < -1e-9 or abs(w.sum()-1) > 1e-8:
        raise ValueError("Only fully invested long-only targets are supported")
    if cost_rate < 0 or cost_rate >= 1:
        raise ValueError("Cost rate must be in [0, 1)")
    if cost_rate == 0:
        return 1., float(np.abs(w-a).sum())
    equation = lambda alpha: alpha + cost_rate * float(np.abs(alpha*w-a).sum()) - 1
    alpha = float(brentq(equation, 0., 1., xtol=1e-14))
    return alpha, float(np.abs(alpha*w-a).sum())


def hold_without_rebalancing(weights: np.ndarray, returns: np.ndarray
                             ) -> tuple[np.ndarray, np.ndarray]:
    """Actual buy-and-hold daily returns and terminal drifted portfolio weights."""
    w = np.asarray(weights, float).copy()
    returns = np.asarray(returns, float)
    if returns.ndim != 2 or returns.shape[1] != len(w):
        raise ValueError("Invalid holding-period return matrix")
    if not np.isfinite(returns).all() or (returns <= -1).any():
        raise ValueError("Non-finite returns or non-positive prices")
    portfolio = np.empty(len(returns))
    for i, ret in enumerate(returns):
        risky_values = w * (1 + ret)
        growth = float(risky_values.sum())
        if growth <= 0:
            raise ValueError("Portfolio wealth must remain positive")
        portfolio[i] = growth - 1
        w = risky_values / growth
    return portfolio, w


def performance(returns: np.ndarray, cost_bps: float) -> dict[str, float | int]:
    r = np.asarray(returns, float)
    if len(r) < 2 or not np.isfinite(r).all() or (r <= -1).any():
        raise ValueError("A finite positive-wealth return series is required")
    wealth = np.r_[1., np.cumprod(1+r)]  # include pre-investment capital in high-water mark
    total = float(wealth[-1]-1)
    std = float(np.std(r, ddof=1))
    q05 = float(np.quantile(r, .05))
    tail = r[r <= q05]
    return {"annualized_net_return": float(wealth[-1]**(252/len(r))-1),
            "annualized_volatility": float(std*np.sqrt(252)),
            "sharpe_rf0": float(np.mean(r)/std*np.sqrt(252)) if std else 0.,
            "max_drawdown": float(np.min(wealth/np.maximum.accumulate(wealth)-1)),
            "historical_var_95_daily": max(0., -q05),
            "historical_expected_shortfall_95_daily": max(0., -float(tail.mean())),
            "total_return": total, "days": len(r),
            "transactions_cost_bps_per_turnover": cost_bps}


@dataclass
class RebalanceEvent:
    signal_index: int
    execution_index: int
    end_index: int
    weights: np.ndarray
    solver_status: str = "fixed weights"


def simulate_schedule(close: pd.DataFrame, events: list[RebalanceEvent],
                      cost_bps: float, liquidate: bool = True
                      ) -> tuple[pd.Series, list[dict], list[dict]]:
    """Simulate a fixed signal schedule without allowing the future to form weights."""
    if not events:
        raise ValueError("No rebalance events")
    daily_returns = close.pct_change(fill_method=None)
    pre = np.zeros(close.shape[1])
    values, indices, rebalance_rows, weight_rows = [], [], [], []
    prior_end = None
    for event in events:
        if event.execution_index <= event.signal_index or event.end_index <= event.execution_index:
            raise ValueError("Execution must follow the signal and precede liquidation")
        if prior_end is not None and event.execution_index != prior_end:
            raise ValueError("Holding intervals must be contiguous and non-overlapping")
        alpha, traded = rebalance_after_cost(pre, event.weights, cost_bps/10000)
        block = daily_returns.iloc[event.execution_index+1:event.end_index+1]
        gross, end_weights = hold_without_rebalancing(event.weights, block.to_numpy())
        net = gross.copy()
        # Payment is at execution close and is included before the first holding
        # day's mark-to-market. No asset earns money on capital used for fees.
        net[0] = alpha*(1+net[0])-1
        values.extend(net.tolist())
        indices.extend(block.index)
        rebalance_rows.append({"Date": close.index[event.signal_index],
                               "Signal_Date": close.index[event.signal_index],
                               "Execution_Date": close.index[event.execution_index],
                               "Exit_Date": close.index[event.end_index],
                               "Turnover": traded, "Cost_fraction_pretrade_NAV": 1-alpha,
                               "5D_Net_Return": float(np.prod(1+net)-1),
                               "Top_Holding": close.columns[int(np.argmax(event.weights))],
                               "Top_Weight": float(np.max(event.weights)),
                               "Solver_Status": event.solver_status})
        for j, ticker in enumerate(close.columns):
            weight_rows.append({"Signal_Date": close.index[event.signal_index],
                                "Execution_Date": close.index[event.execution_index],
                                "Ticker": ticker, "Pretrade_Weight": float(pre[j]),
                                "Target_Weight": float(event.weights[j]),
                                "End_Weight": float(end_weights[j]),
                                "Signed_trade_fraction_pretrade_NAV": float(alpha*event.weights[j]-pre[j])})
        pre, prior_end = end_weights, event.end_index
    if liquidate and cost_bps > 0:
        # The final mark is realized in cash; identical exit costs apply to all strategies.
        values[-1] = (1+values[-1])*(1-cost_bps/10000)-1
        rebalance_rows[-1]["5D_Net_Return"] = (1+rebalance_rows[-1]["5D_Net_Return"])*(1-cost_bps/10000)-1
    result = pd.Series(values, index=pd.DatetimeIndex(indices), dtype=float)
    if result.index.duplicated().any():
        raise AssertionError("Backtest generated overlapping daily observations")
    return result, rebalance_rows, weight_rows


def market_quality(frame: pd.DataFrame) -> dict[str, Any]:
    ohlc_bad = ((frame.High < frame[["Open", "Close"]].max(axis=1))
                | (frame.Low > frame[["Open", "Close"]].min(axis=1)) | (frame.High < frame.Low))
    macro = {}
    for field in ["Market_Return", "GDP_Growth", "Interest_Rate", "VIX"]:
        counts = frame.groupby("Date")[field].nunique()
        macro[field] = {"dates_with_multiple_values": int((counts > 1).sum()),
                        "median_distinct_values_per_date": float(counts.median())}
    return {"ohlc_inconsistent_rows": int(ohlc_bad.sum()),
            "ohlc_inconsistent_fraction": float(ohlc_bad.mean()),
            "duplicated_ticker_dates": int(frame.duplicated(["Ticker", "Date"]).sum()),
            "macro_cross_section_consistency": macro,
            "treatment": "Use Close and Volume only with derived close-based signals; exclude OHLC and incoherent shared-macro fields; do not repair invented prices"}


def prepare_market(c: Any) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    d = pd.read_csv(c.DATA / "nova_market_data.csv")
    c.audit(d, "nova_market_data")
    d["Date"] = pd.to_datetime(d.Date, errors="raise")
    d = d.sort_values(["Ticker", "Date"]).reset_index(drop=True)
    quality = market_quality(d)
    if quality["duplicated_ticker_dates"]:
        raise ValueError("Duplicate Ticker/Date observations; cannot construct a unique price panel")
    if not np.isfinite(d.Close).all() or (d.Close <= 0).any():
        raise ValueError("Non-positive or non-finite Close prices")
    if not np.isfinite(d.Volume).all() or (d.Volume < 0).any():
        raise ValueError("Negative or non-finite volume")
    close = d.pivot(index="Date", columns="Ticker", values="Close").sort_index()
    if close.isna().any().any():
        raise ValueError("Incomplete panel: explicitly model missing sessions instead of filling returns with zero")
    d["Return_Recomputed"] = d.groupby("Ticker").Close.pct_change(fill_method=None)
    d["Momentum_20D_Recomputed"] = d.groupby("Ticker").Close.transform(lambda s: s/s.shift(20)-1)
    d["Volatility_20D_Recomputed"] = d.groupby("Ticker").Return_Recomputed.transform(lambda s: s.rolling(20).std())
    d["Log_Volume"] = np.log1p(d.Volume)
    d["future_5d"] = d.groupby("Ticker").Close.transform(delayed_forward_return)
    d["Execution_Date"] = d.groupby("Ticker").Date.shift(-1)
    d["Target_End_Date"] = d.groupby("Ticker").Date.shift(-6)
    quality["first_20_sessions_excluded_from_model"] = 20
    c.results["data_quality"]["nova_market_data"]["financial_checks"] = quality
    (c.OUT / "m5_market_quality.json").write_text(json.dumps(quality, indent=2))
    return d, close, quality


def module5_6(c: Any) -> None:
    d, close, quality = prepare_market(c)
    dates = close.index.to_numpy()
    split_dates = purge_split_dates(dates)
    fields = ["Ticker", "Sector", "Return_Recomputed", "Momentum_20D_Recomputed",
              "Volatility_20D_Recomputed", "Log_Volume"]
    complete = d[fields + ["future_5d"]].notna().all(axis=1)
    indices = {name: np.flatnonzero(d.Date.isin(split_dates[name]) & complete)
               for name in ("train", "validation", "test")}
    tr, va, te = (indices[name] for name in ("train", "validation", "test"))
    if d.iloc[tr].Target_End_Date.max() >= d.iloc[va].Date.min():
        raise AssertionError("Training label overlaps the validation feature period")
    if d.iloc[va].Target_End_Date.max() >= d.iloc[te].Date.min():
        raise AssertionError("Validation label overlaps the test feature period")
    X, y = d[fields], d.future_5d
    candidates = {
        "Zero-return baseline": DummyRegressor(strategy="constant", constant=0.),
        "Training-mean baseline": DummyRegressor(strategy="mean"),
        "Ridge": Pipeline([("prep", c.preprocessor(X)), ("reg", Ridge(alpha=200))]),
        "RandomForest": Pipeline([("prep", c.preprocessor(X, False)),
                                   ("reg", RandomForestRegressor(n_estimators=100, min_samples_leaf=20,
                                                                 max_features=.75, random_state=c.SEED,
                                                                 n_jobs=2))]),
    }
    comparison = {}
    for name, model in candidates.items():
        model.fit(X.iloc[tr], y.iloc[tr])
        pv = model.predict(X.iloc[va])
        comparison[name] = regression_metrics(y.iloc[va], pv)
        comparison[name]["rank_ic"] = rank_information_coefficient(d.iloc[va].assign(pred=pv), "pred")
    selected = min(comparison, key=lambda name: comparison[name]["mae"])
    selected_ml = min(("Ridge", "RandomForest"), key=lambda name: comparison[name]["mae"])
    champion, challenger = candidates[selected], candidates[selected_ml]
    usable = d[fields].notna().all(axis=1)
    d["Champion_Prediction"] = np.nan
    d["pred5d"] = np.nan
    d.loc[usable, "Champion_Prediction"] = champion.predict(X.loc[usable])
    d.loc[usable, "pred5d"] = challenger.predict(X.loc[usable])
    test = {}
    for name, model in candidates.items():
        pp = model.predict(X.iloc[te])
        test[name] = regression_metrics(y.iloc[te], pp)
        test[name]["rank_ic"] = rank_information_coefficient(d.iloc[te].assign(pred=pp), "pred")
    joblib.dump(champion, c.MODELS / "m5_return_model.joblib")
    joblib.dump(challenger, c.MODELS / "m5_ml_challenger_model.joblib")
    exported = d.iloc[te][["Date", "Execution_Date", "Target_End_Date", "Ticker", "Close", "future_5d",
                           "pred5d", "Champion_Prediction"]].copy()
    exported["Split"] = "test"
    exported["ML_Challenger"] = selected_ml
    exported["Forecast_Champion"] = selected
    exported.to_csv(c.OUT / "m5_market_predictions.csv", index=False)
    # Frozen ML and policy weights are chosen from training/validation, then only
    # observed prices are allowed to evolve these holdings during test.
    prediction = d.pivot(index="Date", columns="Ticker", values="pred5d").reindex(columns=close.columns)
    rets = close.pct_change(fill_method=None)
    start_test = int(np.flatnonzero(dates == split_dates["test"][0])[0])
    schedule = {name: [] for name in ["Equal weight", "Markowitz (historical)", "ML-optimized", "ML top five"]}
    weight_decision_rows = []
    for signal_idx in range(start_test, len(dates)-6, 5):
        history = rets.iloc[signal_idx-59:signal_idx+1]  # exactly 60 sessions through the signal
        if len(history) != 60 or not np.isfinite(history.to_numpy()).all():
            raise ValueError("Insufficient complete covariance history")
        covariance = history.cov().to_numpy()*5 + np.eye(close.shape[1])*1e-7
        historical_mean = history.mean().to_numpy()*5
        ml_mean = prediction.loc[close.index[signal_idx]].to_numpy()
        traditional, status_trad = solve_weights(historical_mean, covariance)
        ml, status_ml = solve_weights(ml_mean, covariance)
        order = np.argsort(-ml_mean, kind="stable")
        top5 = np.zeros(close.shape[1]); top5[order[:5]] = .2
        weights = {"Equal weight": (np.full(close.shape[1], 1/close.shape[1]), "fixed weights"),
                   "Markowitz (historical)": (traditional, status_trad),
                   "ML-optimized": (ml, status_ml), "ML top five": (top5, "fixed top-five")}
        for name, (w, status) in weights.items():
            schedule[name].append(RebalanceEvent(signal_idx, signal_idx+1, signal_idx+6, w, status))
        for rank, ticker_idx in enumerate(order, 1):
            weight_decision_rows.append({"Signal_Date": close.index[signal_idx],
                                        "Execution_Date": close.index[signal_idx+1],
                                        "Ticker": close.columns[ticker_idx],
                                        "Predicted_Return": float(ml_mean[ticker_idx]), "Rank": rank,
                                        "Top_Five_Selected": bool(rank <= 5)})
    pd.DataFrame(weight_decision_rows).to_csv(c.OUT / "m5_rebalance_rankings.csv", index=False)
    performance_by_cost, all_rebalances, all_weights, base_returns, paths = {}, [], [], {}, {}
    for bps in [0, 5, 10, 25, 50]:
        performance_by_cost[str(bps)] = {}
        for name, events in schedule.items():
            r, rows, weight_rows = simulate_schedule(close, events, bps)
            perf = performance(r.to_numpy(), bps)
            perf["total_gross_traded_notional_per_NAV"] = float(sum(row["Turnover"] for row in rows) + 1.)
            performance_by_cost[str(bps)][name] = perf
            if bps == 10:
                base_returns[name] = r
                paths[name] = pd.concat([pd.Series([1.], index=[close.index[events[0].execution_index]]), (1+r).cumprod()])
                for row in rows:
                    row["Strategy"] = name
                for row in weight_rows:
                    row["Strategy"] = name
                all_rebalances.extend(rows); all_weights.extend(weight_rows)
    pd.DataFrame(all_rebalances).to_csv(c.OUT / "m6_rebalance_portfolios.csv", index=False)
    pd.DataFrame(all_weights).to_csv(c.OUT / "m6_all_weights.csv", index=False)
    pd.DataFrame(base_returns).to_csv(c.OUT / "m6_daily_net_returns.csv", index_label="Date")
    wealth_frame = pd.DataFrame(paths)
    wealth_frame.to_csv(c.OUT / "m6_equity_curves.csv", index_label="Date")
    sensitivity_rows = [{"Cost_bps_per_traded_notional": bps, "Strategy": name, **stats}
                        for bps, models in performance_by_cost.items() for name, stats in models.items()]
    pd.DataFrame(sensitivity_rows).to_csv(c.OUT / "m6_cost_sensitivity.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 4.3))
    wealth_frame[["Equal weight", "Markowitz (historical)", "ML-optimized"]].plot(ax=ax)
    ax.set_title("Delayed-execution holdout portfolios after trading costs")
    ax.set_ylabel("Wealth per initial unit")
    ax.grid(axis="y", alpha=.18)
    fig.tight_layout(); fig.savefig(c.CHART / "m6_portfolios.png", dpi=160); plt.close(fig)
    # Paired date blocks preserve more temporal dependence than iid daily resampling.
    difference = (base_returns["ML-optimized"] - base_returns["Equal weight"]).to_numpy()
    rng = np.random.default_rng(c.SEED)
    n = len(difference); block = 20
    bootstrap = []
    for _ in range(500):
        starts = rng.integers(0, n, size=int(np.ceil(n/block)))
        sample = np.concatenate([difference[(s+np.arange(block)) % n] for s in starts])[:n]
        bootstrap.append(float(sample.mean()*252))
    ci = np.quantile(bootstrap, [.025, .975]).tolist()
    main_perf = {name: performance_by_cost["10"][name]
                 for name in ["Equal weight", "Markowitz (historical)", "ML-optimized"]}
    split_record = {}
    for name, idx in indices.items():
        group = d.iloc[idx]
        split_record[name] = {"rows": len(group), "feature_first_date": str(group.Date.min().date()),
                              "feature_last_date": str(group.Date.max().date()),
                              "last_target_end_date": str(group.Target_End_Date.max().date())}
    best_baseline = min(("Zero-return baseline", "Training-mean baseline"), key=lambda k: comparison[k]["mae"])
    ranking_pass = bool(comparison[selected_ml]["rank_ic"] is not None and comparison[selected_ml]["rank_ic"] > 0)
    baseline_pass = comparison[selected_ml]["mae"] < comparison[best_baseline]["mae"]
    c.results["modules"]["5"] = {
        "title": "Equity forecasting and delayed stock ranking", "selected_model": selected,
        "selected_ml_model": selected_ml, "validation": comparison, "test_by_model": test,
        "test": {**test[selected], "samples": len(te)}, "ml_challenger_test": test[selected_ml],
        "test_rebalance_dates": len(schedule["Equal weight"]),
        "top5_net_total_return": performance_by_cost["10"]["ML top five"]["total_return"],
        "equal15_net_total_return": main_perf["Equal weight"]["total_return"],
        "equal15_gross_total_return_for_ranking_reference": performance_by_cost["0"]["Equal weight"]["total_return"],
        "top5_gross_total_return": performance_by_cost["0"]["ML top five"]["total_return"],
        "validation_ml_beats_baseline_mae": bool(baseline_pass),
        "validation_ml_positive_rank_ic": ranking_pass, "splits": split_record,
        "quality": quality,
        "recommendation": "Research only; data quality defects and weak evidence do not establish tradable stock-selection alpha",
        "assumptions": [
            "Feature clock is close of session t; execute at the close of t+1; hold through close t+6",
            "Target = Close(t+6)/Close(t+1)-1; six-session purges prevent label overlap across split boundaries",
            "Return, 20-session momentum and volatility are recomputed per ticker from past Close; initial 20 sessions omitted",
            "Open/High/Low and shared macro fields excluded because of observed financial consistency defects",
            "Forecast champion competes with zero and training-mean baselines; top-five and ML portfolio remain named ML challengers",
            "Top-five and equal-weight results both incur identical traded-notional costs and final liquidation",
            "The former test sample has been inspected in the earlier project; this revision is a held-back rerun, not fresh external validation",
            "One-session close execution is a conservative research convention; real closing-auction fills and market impact remain unverified",
        ]}
    c.results["modules"]["6"] = {
        "title": "Portfolio optimization with drift and self-financing costs", "strategies": main_perf,
        "rebalance_dates": len(schedule["Equal weight"]), "cost_sensitivity": performance_by_cost,
        "ml_minus_equal_annualized_mean_difference_95pct_block_interval": ci,
        "block_bootstrap_sessions": block, "block_bootstrap_replicates": 500,
        "test_start": str(base_returns["Equal weight"].index.min().date()),
        "test_end": str(base_returns["Equal weight"].index.max().date()),
        "solver_fallbacks": sum("fallback" in row["Solver_Status"] for row in all_rebalances),
        "recommendation": "Maintain diversified benchmark exposure as the reference; require fresh executable evidence before active ML allocation",
        "assumptions": [
            "Exactly 60 close-return observations ending at signal t estimate five-session covariance and historical mean",
            "Signal t becomes holdings at t+1 close, after a full session; covariance/weights do not use that future close",
            "Buy-and-hold portfolio weights drift between five-session rebalances; share counts remain fixed and turnover uses actual pretrade weights",
            "Long-only fully invested portfolios; 35% maximum target stock weight; drift can temporarily exceed this target cap",
            "Self-financing cost alpha solves alpha + c*sum(abs(alpha*target-pretrade)) = 1",
            "10 bp per unit of actual buy-plus-sell notional is the prespecified base; 0/5/25/50 bp are sensitivity scenarios, not tuned choices",
            "Final positions are liquidated with the same per-notional fee; initial wealth of one is included in drawdown high-water marks",
            "Sharpe assumes zero risk-free rate and 252 sessions; VaR is an empirical daily loss quantile and ES is the mean loss beyond that quantile; neither is a regulatory estimate",
            "A non-survivorship-adjusted synthetic 15-stock panel cannot establish real-world alpha",
        ]}
    c.save()


def stressed_coverage(buffer: np.ndarray, stress_gap: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Coverage exists only for a positive funding need; surplus is marked NaN."""
    buffer, stress_gap = np.asarray(buffer, float), np.asarray(stress_gap, float)
    positive = stress_gap > 0
    cover = np.full(len(stress_gap), np.nan)
    cover[positive] = buffer[positive]/stress_gap[positive]
    return cover, positive


def module7(c: Any) -> None:
    d = pd.read_csv(c.DATA / "nova_liquidity.csv")
    c.audit(d, "nova_liquidity")
    d["Date"] = pd.to_datetime(d.Date, errors="raise")
    d = d.sort_values("Date").reset_index(drop=True)
    if d.Date.duplicated().any():
        raise ValueError("Duplicate liquidity dates")
    fields = ["Liquidity_Gap", "Liquidity_Buffer", "Deposits", "Loan_Disbursements", "Loan_Repayments",
              "Wholesale_Funding", "Cash", "Securities_Holdings", "Interest_Rate", "Market_Stress",
              "Expected_Inflows", "Expected_Outflows"]
    if not np.isfinite(d[fields].to_numpy()).all():
        raise ValueError("Liquidity inputs contain non-finite values")
    discrepancy = abs(d.Liquidity_Gap - (d.Expected_Outflows-d.Expected_Inflows))
    c.results["data_quality"]["nova_liquidity"]["gap_reconciliation_max_absolute_error"] = float(discrepancy.max())
    for lag in [1, 5, 20]:
        d[f"gap_lag_{lag}"] = d.Liquidity_Gap.shift(lag)
    d["gap_roll_5"] = d.Liquidity_Gap.rolling(5).mean()
    d["gap_roll_20"] = d.Liquidity_Gap.rolling(20).mean()
    d["next_gap"] = d.Liquidity_Gap.shift(-1)
    d["Target_Date"] = d.Date.shift(-1)
    model_fields = fields + ["gap_lag_1", "gap_lag_5", "gap_lag_20", "gap_roll_5", "gap_roll_20"]
    use = d.dropna(subset=model_fields + ["next_gap", "Target_Date"]).reset_index(drop=True)
    n = len(use); a, b = int(.6*n), int(.8*n)
    # Last development label would be observed at the next split's first date.
    # Purge it so every label precedes that boundary strictly.
    tr = np.arange(0, a-1); va = np.arange(a, b-1); te = np.arange(b, n)
    assert use.iloc[tr].Target_Date.max() < use.iloc[va].Date.min()
    assert use.iloc[va].Target_Date.max() < use.iloc[te].Date.min()
    X, y = use[model_fields], use.next_gap
    models = {
        "Training mean": DummyRegressor(strategy="mean"),
        "Training median": DummyRegressor(strategy="median"),
        "Ridge": Pipeline([("prep", c.preprocessor(X)), ("reg", Ridge(alpha=100))]),
        "HistGradientBoost": HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=12,
                                                           l2_regularization=5, random_state=c.SEED),
    }
    validation, predictions = {}, {}
    for name, model in models.items():
        model.fit(X.iloc[tr], y.iloc[tr])
        validation[name] = regression_metrics(y.iloc[va], model.predict(X.iloc[va]))
        predictions[name] = model.predict(X.iloc[te])
    validation["Persistence"] = regression_metrics(y.iloc[va], X.iloc[va].Liquidity_Gap)
    predictions["Persistence"] = X.iloc[te].Liquidity_Gap.to_numpy()
    selected = min(validation, key=lambda name: validation[name]["mae"])
    test = {name: regression_metrics(y.iloc[te], pp) for name, pp in predictions.items()}
    if selected == "Persistence":
        all_prediction = use.Liquidity_Gap.to_numpy()
        model_artifact = {"method": "persistence", "feature": "Liquidity_Gap"}
    else:
        all_prediction = models[selected].predict(X)
        model_artifact = models[selected]
    joblib.dump(model_artifact, c.MODELS / "m7_liquidity_model.joblib")
    use["Forecast_next_gap"] = all_prediction
    use["Stress_gap_today"] = use.Liquidity_Gap+.20*use.Expected_Outflows+.15*use.Expected_Inflows
    use["Stressed_buffer_coverage"], need = stressed_coverage(use.Liquidity_Buffer, use.Stress_gap_today)
    use["Coverage_Status"] = np.where(need, "positive funding need", "no positive funding need")
    use["Stress_Buffer_Shortfall"] = np.maximum(use.Stress_gap_today-use.Liquidity_Buffer, 0.)
    tdf = use.iloc[te].copy()
    tdf["Split"] = "test"
    tdf[["Date", "Target_Date", "Liquidity_Gap", "next_gap", "Forecast_next_gap", "Stress_gap_today",
         "Liquidity_Buffer", "Stressed_buffer_coverage", "Coverage_Status", "Stress_Buffer_Shortfall",
         "Split"]].to_csv(c.OUT / "m7_liquidity_holdout.csv", index=False)
    stress_rows = []
    for name, out_shock, in_shock in [("No added stress", 0., 0.), ("Base stress", .2, .15),
                                       ("Severe stress", .4, .3), ("Extreme sensitivity", 1., .5)]:
        gap = tdf.Liquidity_Gap+out_shock*tdf.Expected_Outflows+in_shock*tdf.Expected_Inflows
        coverage, positive = stressed_coverage(tdf.Liquidity_Buffer, gap)
        stress_rows.append({"Scenario": name, "Outflow_Increase": out_shock, "Inflow_Reduction": in_shock,
                            "Gap_95th_Percentile": float(gap.quantile(.95)),
                            "Minimum_Coverage_Positive_Gap": float(np.nanmin(coverage)) if positive.any() else None,
                            "Buffer_Exceedances": int((gap>tdf.Liquidity_Buffer).sum()),
                            "Maximum_Shortfall": float(np.maximum(gap-tdf.Liquidity_Buffer, 0).max())})
    pd.DataFrame(stress_rows).to_csv(c.OUT / "m7_stress_scenarios.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 4.3))
    ax.plot(tdf.Target_Date, tdf.next_gap, color="#7F94A6", linewidth=.8, label="Actual next-day gap")
    ax.plot(tdf.Target_Date, tdf.Forecast_next_gap, color="#116C81", linewidth=1.6, label=selected)
    ax.set_title("Liquidity holdout forecast and actual gap")
    ax.set_ylabel("Unspecified source monetary units")
    ax.legend(); fig.tight_layout(); fig.savefig(c.CHART / "m7_liquidity.png", dpi=160); plt.close(fig)
    finite_coverage = tdf.Stressed_buffer_coverage.dropna()
    split_records = {name: {"rows": len(idx), "feature_first_date": str(use.iloc[idx].Date.min().date()),
                           "feature_last_date": str(use.iloc[idx].Date.max().date()),
                           "last_target_date": str(use.iloc[idx].Target_Date.max().date())}
                     for name, idx in [("train", tr), ("validation", va), ("test", te)]}
    selected_ml = min(("Ridge", "HistGradientBoost"), key=lambda k: validation[k]["mae"])
    best_constant = min(("Training mean", "Training median"), key=lambda k: validation[k]["mae"])
    c.results["modules"]["7"] = {
        "title": "Supplementary treasury and liquidity risk", "rows": len(d), "selected_model": selected,
        "selected_ml_model": selected_ml, "validation": validation, "test_by_model": test,
        "test_mae": test[selected]["mae"], "test_rmse": test[selected]["rmse"],
        "test_naive_last_gap_mae": test["Persistence"]["mae"],
        "test_training_mean_mae": test["Training mean"]["mae"],
        "test_training_median_mae": test["Training median"]["mae"],
        "validation_ml_beats_constant_baseline": bool(validation[selected_ml]["mae"] < validation[best_constant]["mae"]),
        "gap_95th_percentile_source_units": float(d.Liquidity_Gap.quantile(.95)),
        "stressed_gap_p95_source_units": float(tdf.Stress_gap_today.quantile(.95)),
        "buffer_coverage_min_under_stress": float(finite_coverage.min()) if len(finite_coverage) else None,
        "stress_exceedances": int((tdf.Stress_gap_today>tdf.Liquidity_Buffer).sum()),
        "stress_scenarios": stress_rows, "splits": split_records,
        "recommendation": "Use the validation-selected forecast including simple baselines; treasury stress policy is separate from forecast complexity",
        "assumptions": [
            "Supplementary Module 7 uses the supplied file; no Module 8 task was invented",
            "End-of-day t features forecast next observed business-day gap; last train and validation targets are purged at boundaries",
            "Constant training-mean and median forecasts compete with persistence and ML using validation MAE",
            "Same-day accounting stress is separate from next-day model forecasting; positive gap means funding shortfall before buffer",
            "Base stress adds 20% of expected outflows and removes 15% of inflows; severe and extreme assumptions are sensitivities",
            "Coverage is undefined for non-positive stressed gaps and explicitly marked as no positive funding need",
            "The supplied Liquidity_Buffer is a synthetic balance-sheet measure, not regulatory LCR or a forecast of cumulative 30-day outflows",
            "Previously viewed historical test rows provide retrospective regression evidence; fresh external validation is still required",
            "Source monetary units and timing of realized inflows/outflows require confirmation; this data does not derive a crore capital reserve",
        ]}
    c.save()
