"""Reviewed HFT and option-pricing modules for the NovaFin teaching project.

The supplied HFT data cannot support executable 100 ms P&L: timestamps have
minute precision and fills are unobserved. Scores below are event diagnostics.
Options use a European, no-dividend Black-Scholes model. Rates and volatilities
are decimals, maturity is years, and prices are per underlying unit.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm, t as student_t
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score, log_loss, mean_absolute_error,
    mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

CLASSES = ["DOWN", "FLAT", "UP"]
HFT_FIELDS = [
    "Stock", "Event_Type", "Trade_Side", "OBI_Level1_Recomputed",
    "OBI_3Level_Recomputed", "Relative_Spread_Recomputed", "Log_Total_Depth",
    "Microprice_Deviation_Relative", "Last_Deviation_Relative",
    "Short_Term_Volatility", "Order_Arrival_Rate", "Cancellation_Rate",
    "Log_Trade_Volume",
]
OPTION_FIELDS = [
    "Underlying", "Option_Type", "Strike", "Spot", "Time_to_Maturity",
    "Volatility", "Interest_Rate", "BS_Recomputed",
]


def _validate_numeric(frame, names, positive=(), nonnegative=()):
    """Reject malformed finance inputs instead of hiding them with floors."""
    missing = sorted(set(names) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required fields: {missing}")
    values = frame[list(names)].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError("Required numerical fields contain nonfinite values")
    for name in positive:
        if (values[name] <= 0).any():
            raise ValueError(f"{name} must be strictly positive")
    for name in nonnegative:
        if (values[name] < 0).any():
            raise ValueError(f"{name} must be nonnegative")


def build_hft_features(frame):
    """Build an explicit, common predictor matrix with no future columns."""
    prices = [f"{side}_Price_{level}" for side in ("Bid", "Ask") for level in (1, 2, 3)]
    sizes = [f"{side}_Size_{level}" for side in ("Bid", "Ask") for level in (1, 2, 3)]
    flows = ["Trade_Volume", "Short_Term_Volatility", "Order_Arrival_Rate", "Cancellation_Rate"]
    _validate_numeric(frame, prices + sizes + flows + ["Last_Price"],
                      positive=prices + ["Last_Price"], nonnegative=sizes + flows)
    if (frame.Ask_Price_1 < frame.Bid_Price_1).any():
        raise ValueError("Crossed best bid/ask book cannot be used without repair")
    for side in ("Stock", "Event_Type", "Trade_Side"):
        if side not in frame or frame[side].isna().any():
            raise ValueError(f"Missing HFT categorical field {side}")
    bids = frame[[f"Bid_Size_{i}" for i in (1, 2, 3)]].sum(axis=1)
    asks = frame[[f"Ask_Size_{i}" for i in (1, 2, 3)]].sum(axis=1)
    depth1 = frame.Bid_Size_1 + frame.Ask_Size_1
    depth3 = bids + asks
    if (depth1 <= 0).any() or (depth3 <= 0).any():
        raise ValueError("At least one quote size per side pair must be positive")
    mid = (frame.Bid_Price_1 + frame.Ask_Price_1) / 2
    micro = (frame.Ask_Price_1 * frame.Bid_Size_1 + frame.Bid_Price_1 * frame.Ask_Size_1) / depth1
    out = frame[["Stock", "Event_Type", "Trade_Side"]].copy()
    out["OBI_Level1_Recomputed"] = (frame.Bid_Size_1 - frame.Ask_Size_1) / depth1
    out["OBI_3Level_Recomputed"] = (bids - asks) / depth3
    out["Relative_Spread_Recomputed"] = (frame.Ask_Price_1 - frame.Bid_Price_1) / mid
    out["Log_Total_Depth"] = np.log1p(depth3)
    out["Microprice_Deviation_Relative"] = (micro - mid) / mid
    out["Last_Deviation_Relative"] = (frame.Last_Price - mid) / mid
    out["Short_Term_Volatility"] = frame.Short_Term_Volatility
    out["Order_Arrival_Rate"] = frame.Order_Arrival_Rate
    out["Cancellation_Rate"] = frame.Cancellation_Rate
    out["Log_Trade_Volume"] = np.log1p(frame.Trade_Volume)
    return out[HFT_FIELDS]


def hft_signals(probabilities, classes, threshold):
    """Abstain on ties, low confidence, and the explicit no-trade policy."""
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 2 or p.shape[1] != len(classes):
        raise ValueError("Class labels and probability columns do not agree")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Invalid class probabilities")
    if not np.allclose(p.sum(axis=1), 1, atol=1e-6):
        raise ValueError("Probabilities must sum to one")
    if threshold is None:
        return np.zeros(len(p), dtype=int)
    if not 0 <= threshold <= 1:
        raise ValueError("Signal threshold must lie in [0, 1]")
    classes = list(classes)
    up, down = p[:, classes.index("UP")], p[:, classes.index("DOWN")]
    return np.where((up >= threshold) & (up > down), 1,
                    np.where((down >= threshold) & (down > up), -1, 0))


def event_returns(signal, future_return, relative_spread, fee_bps=1.0):
    """Non-compoundable research proxy; costs apply only when a signal trades."""
    s, ret, spread = np.broadcast_arrays(np.asarray(signal),
                                         np.asarray(future_return, float),
                                         np.asarray(relative_spread, float))
    if not np.isin(s, [-1, 0, 1]).all():
        raise ValueError("Signal must be -1, 0, or 1")
    if not np.isfinite(ret).all() or not np.isfinite(spread).all() or (spread < 0).any() or fee_bps < 0:
        raise ValueError("Invalid event return, spread or fee")
    return np.where(s != 0, s * ret - spread - fee_bps / 10000, 0.0)


def select_hft_policy(probabilities, classes, future_return, spread, days,
                      thresholds=None, min_signals=100, fee_bps=1.0):
    """Validation-only selection against a zero-payoff no-trade alternative.

    The objective is the mean daily proxy per observed event, including zero
    returns on unselected events. This compares coverage as well as payoff.
    It must not be interpreted as the return on invested capital.
    """
    thresholds = list(np.arange(.40, .901, .05)) if thresholds is None else list(thresholds)
    trials = {"no_trade": {"signals": 0, "eligible": True,
                            "mean_daily_proxy_per_observed_event": 0.0}}
    selected, best = None, 0.0
    for threshold in thresholds:
        signal = hft_signals(probabilities, classes, float(threshold))
        proxy = event_returns(signal, future_return, spread, fee_bps)
        daily = pd.DataFrame({"day": days, "proxy": proxy}).groupby("day").proxy.mean()
        eligible = int(np.count_nonzero(signal)) >= min_signals
        score = float(daily.mean())
        trials[f"{threshold:.2f}"] = {
            "signals": int(np.count_nonzero(signal)), "eligible": eligible,
            "mean_daily_proxy_per_observed_event": score,
        }
        # Keep no-trade on zero ties; prefer earlier/lower thresholds on exact ties.
        if eligible and score > best:
            selected, best = float(threshold), score
    return selected, trials


def _multiclass_metrics(y, prediction, probabilities, classes):
    return {
        "n": int(len(y)), "accuracy": float(accuracy_score(y, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
        "macro_f1": float(f1_score(y, prediction, labels=CLASSES, average="macro", zero_division=0)),
        "log_loss": float(log_loss(y, probabilities, labels=list(classes))),
        "confusion_matrix": confusion_matrix(y, prediction, labels=CLASSES).tolist(),
        "confusion_matrix_label_order": CLASSES,
        "per_class": classification_report(y, prediction, labels=CLASSES, output_dict=True, zero_division=0),
    }


def _signal_summary(signal, ret, spread, days, fee_bps=1.0):
    net = event_returns(signal, ret, spread, fee_bps)
    active = np.asarray(signal) != 0
    daily = pd.DataFrame({"day": days, "proxy": net, "active": active})
    means = daily.groupby("day").proxy.mean()
    n = len(means)
    radius = float(student_t.ppf(.975, n - 1) * means.std(ddof=1) / np.sqrt(n)) if n > 1 else None
    point = float(means.mean())
    return {
        "signals": int(active.sum()), "observed_events": int(len(active)),
        "signal_fraction": float(active.mean()),
        "mean_net_return_per_signal": float(net[active].mean()) if active.any() else None,
        "net_positive_fraction": float((net[active] > 0).mean()) if active.any() else None,
        "mean_daily_proxy_per_observed_event": point,
        "trading_day_clusters": n,
        "day_mean_approximate_95pct_interval": [point - radius, point + radius] if radius is not None else None,
        "uncertainty_note": "Student t interval across daily mean proxies; only four test days, not proof of stable performance; no event independence assumed.",
        "fee_bps_per_round_trip": float(fee_bps),
        "interpretation": "Unexecuted non-compoundable event-return proxy, not portfolio P&L or annualized return",
    }


def module9(c):
    with zipfile.ZipFile(c.DATA / "nova_hft_orderbook.zip") as archive:
        with archive.open("nova_hft_orderbook.csv") as stream:
            d = pd.read_csv(stream)
    c.audit(d, "nova_hft_orderbook")
    if not set(d.Price_Move_Class).issubset(CLASSES) or d.Price_Move_Class.isna().any():
        raise ValueError("Unexpected HFT labels")
    _validate_numeric(d, ["Future_Return_100ms", "Future_Price_100ms", "Mid_Price"],
                      positive=["Future_Price_100ms", "Mid_Price"])
    d["Source_Row_ID"] = np.arange(len(d), dtype=int)
    minute_only = bool(d.Timestamp.astype(str).str.fullmatch(r"\d{2}-\d{2}-\d{4} \d{2}:\d{2}").all())
    d["Trading_Day"] = pd.to_datetime(d.Trading_Day, format="%d-%m-%Y", errors="raise")
    d["EventDT"] = pd.to_datetime(d.Timestamp, dayfirst=True, errors="raise")
    if not d.EventDT.dt.normalize().equals(d.Trading_Day):
        raise ValueError("Timestamp date and Trading_Day disagree")
    d = d.sort_values(["Trading_Day", "EventDT", "Source_Row_ID"], kind="stable").reset_index(drop=True)
    x = build_hft_features(d)
    days = np.sort(d.Trading_Day.unique())
    if len(days) < 10:
        raise ValueError("At least ten distinct days are required for HFT split")
    a, b = int(.6 * len(days)), int(.8 * len(days))
    tr = np.flatnonzero(d.Trading_Day.isin(days[:a]))
    va = np.flatnonzero(d.Trading_Day.isin(days[a:b]))
    te = np.flatnonzero(d.Trading_Day.isin(days[b:]))
    y = d.Price_Move_Class
    for idx in (tr, va, te):
        if set(y.iloc[idx]) != set(CLASSES):
            raise ValueError("Every HFT split must contain all three classes")
    models = {
        "Most frequent": Pipeline([("prep", c.preprocessor(x)), ("clf", DummyClassifier(strategy="most_frequent"))]),
        "Always FLAT": Pipeline([("prep", c.preprocessor(x)), ("clf", DummyClassifier(strategy="constant", constant="FLAT"))]),
        "Logistic": Pipeline([("prep", c.preprocessor(x)), ("clf", LogisticRegression(max_iter=1000, random_state=c.SEED))]),
        "HistGradientBoost": Pipeline([("prep", c.preprocessor(x)), ("clf", HistGradientBoostingClassifier(
            max_iter=100, max_leaf_nodes=16, learning_rate=.08, early_stopping=False, random_state=c.SEED))]),
    }
    validation = {}
    for name, model in models.items():
        model.fit(x.iloc[tr], y.iloc[tr])
        probs = model.predict_proba(x.iloc[va])
        validation[name] = _multiclass_metrics(y.iloc[va], model.predict(x.iloc[va]), probs, model.classes_)
    selected = max(validation, key=lambda name: validation[name]["macro_f1"])
    model = models[selected]
    val_probs = model.predict_proba(x.iloc[va])
    selected_threshold, trials = select_hft_policy(
        val_probs, model.classes_, d.Future_Return_100ms.iloc[va].to_numpy(),
        x.Relative_Spread_Recomputed.iloc[va].to_numpy(), d.Trading_Day.iloc[va].to_numpy())
    # All choices are now frozen. Report test diagnostics for each candidate;
    # those comparisons never feed back into selection.
    test_comparison = {}
    for name, candidate in models.items():
        probs = candidate.predict_proba(x.iloc[te])
        test_comparison[name] = _multiclass_metrics(y.iloc[te], candidate.predict(x.iloc[te]), probs, candidate.classes_)
    test_probs = model.predict_proba(x.iloc[te])
    signals = hft_signals(test_probs, model.classes_, selected_threshold)
    ret, spread = d.Future_Return_100ms.iloc[te].to_numpy(), x.Relative_Spread_Recomputed.iloc[te].to_numpy()
    tdays = d.Trading_Day.iloc[te].to_numpy()
    stats = _signal_summary(signals, ret, spread, tdays)
    signal_data = d.iloc[te][["Source_Row_ID", "Trading_Day", "Timestamp", "Stock", "Price_Move_Class", "Future_Return_100ms"]].copy()
    signal_data["Split"] = "test"
    signal_data["Score_Provenance"] = "train-fitted model; validation-selected model and signal rule"
    signal_data["Relative_Spread"] = spread
    signal_data["Signal"] = signals
    signal_data["Net_event_return_proxy"] = event_returns(signals, ret, spread)
    signal_data["Executable_PnL"] = False
    for j, label in enumerate(model.classes_):
        signal_data["Score_" + str(label)] = test_probs[:, j]
    signal_data.to_csv(c.OUT / "m9_hft_test_signals.csv", index=False)
    daily = signal_data.groupby("Trading_Day").agg(
        observed_events=("Signal", "size"), signals=("Signal", lambda s: int((s != 0).sum())),
        mean_proxy_per_observed_event=("Net_event_return_proxy", "mean"))
    daily.to_csv(c.OUT / "m9_daily_event_diagnostics.csv")
    sensitivity = {str(fee): _signal_summary(signals, ret, spread, tdays, fee) for fee in (0., 1., 2., 5.)}
    provenance = d[["Source_Row_ID", "Trading_Day", "Timestamp", "Stock"]].copy()
    provenance["Split"] = "unused"
    for idx, label in ((tr, "train"), (va, "validation"), (te, "test")):
        provenance.loc[idx, "Split"] = label
    provenance.to_csv(c.OUT / "m9_split_provenance.csv", index=False)
    joblib.dump({
        "model": model, "fields": HFT_FIELDS, "feature_builder": "risk_modules.build_hft_features",
        "threshold": selected_threshold, "classes": list(model.classes_),
        "live_trading_allowed": False, "fee_bps": 1.,
    }, c.MODELS / "m9_hft_model.joblib")
    computed_mid = (d.Bid_Price_1 + d.Ask_Price_1) / 2
    implied_return = d.Future_Price_100ms / computed_mid - 1
    data_checks = {
        "minute_precision_only": minute_only,
        "repeated_stock_minute_rows": int(d.duplicated(["Stock", "EventDT"], keep=False).sum()),
        "provided_mid_max_abs_deviation": float(np.abs(d.Mid_Price - computed_mid).max()),
        "provided_return_max_abs_reconciliation_error": float(np.abs(implied_return - d.Future_Return_100ms).max()),
        "level_order_violations": int(((d.Bid_Price_1 < d.Bid_Price_2) | (d.Bid_Price_2 < d.Bid_Price_3) |
                                       (d.Ask_Price_1 > d.Ask_Price_2) | (d.Ask_Price_2 > d.Ask_Price_3)).sum()),
    }
    c.results["data_quality"]["nova_hft_orderbook"].update(data_checks)
    c.results["modules"]["9"] = {
        "title": "HFT event classification and execution feasibility", "rows": len(d),
        "trading_days": len(days), "class_rates": y.value_counts(normalize=True).to_dict(),
        "selected_model": selected, "model_validation": validation,
        "test_model_comparison": test_comparison,
        "test_balanced_accuracy": test_comparison[selected]["balanced_accuracy"],
        "test_macro_f1": test_comparison[selected]["macro_f1"],
        "selected_threshold_on_validation": selected_threshold,
        "selected_policy": "No trade" if selected_threshold is None else "Research event signals only",
        "validation_signal_trials": trials, "test_signal_stats": stats,
        "test_fee_sensitivity": sensitivity, "data_checks": data_checks,
        "predictors": HFT_FIELDS,
        "splits": {name: {"rows": len(idx), "first_day": str(d.Trading_Day.iloc[idx].min().date()),
                          "last_day": str(d.Trading_Day.iloc[idx].max().date()), "days": int(d.Trading_Day.iloc[idx].nunique())}
                   for name, idx in (("train", tr), ("validation", va), ("test", te))},
        "live_trading_allowed": False,
        "recommendation": "No live HFT allocation: minute timestamps and absent fills cannot establish 100 ms executable returns.",
        "assumptions": [
            "All candidate classifiers receive the identical explicit predictor matrix; bid/ask features are recomputed from current quotes.",
            "Future_Return_100ms, Future_Price_100ms, targets and identifiers are excluded from predictors.",
            "Training, validation and test are separate complete trading days; no event-order assertion within a recorded minute.",
            "Model selected by validation macro F1; signal rule selected on validation equal-day mean proxy per observed event, against no-trade.",
            "Full current relative spread approximates a round trip and 1 bp total fee is assumed; no queue, market impact, latency or fill simulation.",
            "Only four test days; day-level uncertainty is descriptive. Previously inspected source holdouts are retrospectively re-evaluated, not a new blind test.",
            "Score thresholds are operating policies; classifier scores have not been demonstrated to be calibrated probabilities.",
        ],
    }
    c.save()


def black_scholes_greeks(spot, strike, maturity, rate, volatility, is_call):
    """European no-dividend price/Greeks including meaningful boundary cases.

    Theta is per calendar year, rho per absolute 1.0 interest-rate change and
    vega per absolute 1.0 volatility change. One-percentage-point versions are
    separately named. At expiry, ATM delta uses the symmetric 0.5 convention;
    ATM gamma and expiry theta are undefined and returned as NaN. At zero vol
    forward-ATM, gamma is undefined and one-sided vega is the limiting value.
    Negative maturity/volatility and nonpositive spot/strike are rejected.
    """
    raw_call = np.asarray(is_call)
    if not np.isin(raw_call, [False, True]).all():
        raise ValueError("is_call must be boolean (or 0/1)")
    s, k, tt, rr, vv, call = np.broadcast_arrays(
        np.asarray(spot, dtype=float), np.asarray(strike, dtype=float),
        np.asarray(maturity, dtype=float), np.asarray(rate, dtype=float),
        np.asarray(volatility, dtype=float), np.asarray(is_call, dtype=bool))
    if any(not np.isfinite(v).all() for v in (s, k, tt, rr, vv)):
        raise ValueError("Black-Scholes inputs must be finite")
    if (s <= 0).any() or (k <= 0).any() or (tt < 0).any() or (vv < 0).any():
        raise ValueError("Spot/strike must be positive; maturity/volatility nonnegative")
    with np.errstate(over="raise", invalid="raise"):
        try:
            disc_k = k * np.exp(-rr * tt)
        except FloatingPointError as exc:
            raise ValueError("Rate and maturity produce an unrepresentable discount factor") from exc
    deterministic = s - disc_k
    call_price = np.array(np.maximum(deterministic, 0), copy=True)
    put_price = np.array(np.maximum(-deterministic, 0), copy=True)
    active = deterministic > 0
    equality = np.isclose(deterministic, 0., atol=1e-12, rtol=0.)
    call_delta = np.where(equality, .5, active.astype(float))
    delta = np.where(call, call_delta, call_delta - 1.)
    gamma = np.zeros_like(s)
    vega = np.zeros_like(s)
    theta = np.where(call, -rr * disc_k * active, rr * disc_k * (deterministic < 0))
    rho = np.where(call, tt * disc_k * active, -tt * disc_k * (deterministic < 0))
    regular = (tt > 0) & (vv > 0)
    if regular.any():
        sr, kr, tr, r, sig = (v[regular] for v in (s, k, tt, rr, vv))
        root_t = np.sqrt(tr)
        d1 = (np.log(sr / kr) + (r + .5 * sig ** 2) * tr) / (sig * root_t)
        d2 = d1 - sig * root_t
        dk = kr * np.exp(-r * tr)
        call_price[regular] = sr * norm.cdf(d1) - dk * norm.cdf(d2)
        put_price[regular] = dk * norm.cdf(-d2) - sr * norm.cdf(-d1)
        delta[regular] = np.where(call[regular], norm.cdf(d1), norm.cdf(d1) - 1)
        gamma[regular] = norm.pdf(d1) / (sr * sig * root_t)
        vega[regular] = sr * norm.pdf(d1) * root_t
        shared_theta = -sr * norm.pdf(d1) * sig / (2 * root_t)
        theta[regular] = np.where(call[regular], shared_theta - r * dk * norm.cdf(d2),
                                  shared_theta + r * dk * norm.cdf(-d2))
        rho[regular] = np.where(call[regular], tr * dk * norm.cdf(d2), -tr * dk * norm.cdf(-d2))
    kink = equality & ~regular
    gamma = np.where(kink, np.nan, gamma)
    vega = np.where((vv == 0) & (tt > 0) & equality, s * np.sqrt(tt) * norm.pdf(0), vega)
    theta = np.where(tt == 0, np.nan, theta)
    theta = np.where((vv == 0) & (tt > 0) & equality, np.nan, theta)
    rho = np.where((vv == 0) & (tt > 0) & equality, np.nan, rho)
    return {
        "price": np.where(call, call_price, put_price), "delta": delta,
        "gamma": gamma, "vega": vega, "vega_per_1pct": vega / 100.,
        "theta_per_year": theta, "theta_per_calendar_day": theta / 365.,
        "rho": rho, "rho_per_1pct": rho / 100.,
    }


def bs_calc(spot, strike, maturity, rate, volatility, is_call):
    """Compatibility wrapper: price, delta, gamma, vega per absolute vol unit."""
    out = black_scholes_greeks(spot, strike, maturity, rate, volatility, is_call)
    return tuple(out[name] for name in ("price", "delta", "gamma", "vega"))


def option_bounds(spot, strike, maturity, rate, is_call):
    s, k, tt, rr, call = np.broadcast_arrays(np.asarray(spot, float), np.asarray(strike, float),
                                            np.asarray(maturity, float), np.asarray(rate, float),
                                            np.asarray(is_call, bool))
    discounted_strike = k * np.exp(-rr * tt)
    lower = np.where(call, np.maximum(s - discounted_strike, 0), np.maximum(discounted_strike - s, 0))
    upper = np.where(call, s, discounted_strike)
    return lower, upper


class OptionPricer:
    """Serializable selected benchmark/residual estimator for unlabelled inputs."""

    def __init__(self, method="BS only", residual_model=None):
        self.method = method
        self.residual_model = residual_model

    def predict(self, data):
        if not data.Option_Type.isin(["Call", "Put"]).all():
            raise ValueError("Option_Type must be Call or Put")
        call = data.Option_Type.eq("Call")
        bs = black_scholes_greeks(data.Spot, data.Strike, data.Time_to_Maturity,
                                  data.Interest_Rate, data.Volatility, call)["price"]
        frame = data.copy()
        frame["BS_Recomputed"] = bs
        raw = bs if self.residual_model is None else bs + self.residual_model.predict(frame[OPTION_FIELDS])
        lower, upper = option_bounds(data.Spot, data.Strike, data.Time_to_Maturity, data.Interest_Rate, call)
        return np.clip(raw, lower, upper)


def _pricing_metrics(actual, prediction):
    return {"mae": float(mean_absolute_error(actual, prediction)),
            "rmse": float(np.sqrt(mean_squared_error(actual, prediction)))}


def module10(c):
    d = pd.read_csv(c.DATA / "nova_options.csv")
    c.audit(d, "nova_options")
    required = ["Spot", "Strike", "Time_to_Maturity", "Volatility", "Interest_Rate", "Market_Price", "Black_Scholes_Price"]
    _validate_numeric(d, required, positive=["Spot", "Strike"], nonnegative=["Time_to_Maturity", "Volatility", "Market_Price"])
    if d.Option_ID.duplicated().any() or d.Option_ID.isna().any():
        raise ValueError("Option_ID must uniquely identify supplied records")
    if not d.Option_Type.isin(["Call", "Put"]).all():
        raise ValueError("Option_Type must be Call or Put")
    if d.duplicated(["Underlying", "Option_Type", "Strike", "Expiry"]).any():
        raise ValueError("Repeated contract keys require group-based split before evaluation")
    call = d.Option_Type.eq("Call")
    greek = black_scholes_greeks(d.Spot, d.Strike, d.Time_to_Maturity, d.Interest_Rate, d.Volatility, call)
    for name, key in (("BS_Recomputed", "price"), ("Delta", "delta"), ("Gamma", "gamma"), ("Vega", "vega"),
                      ("Vega_Per_1pct", "vega_per_1pct"), ("Theta_Per_Day", "theta_per_calendar_day"),
                      ("Rho_Per_1pct", "rho_per_1pct")):
        d[name] = greek[key]
    lower, upper = option_bounds(d.Spot, d.Strike, d.Time_to_Maturity, d.Interest_Rate, call)
    d["No_Arbitrage_Lower_Bound"] = lower
    d["No_Arbitrage_Upper_Bound"] = upper
    d["Market_Outside_BS_Bounds"] = (d.Market_Price < lower - .01) | (d.Market_Price > upper + .01)
    d["Residual"] = d.Market_Price - d.BS_Recomputed
    tr, remaining = train_test_split(np.arange(len(d)), test_size=.4, random_state=c.SEED)
    va, te = train_test_split(remaining, test_size=.5, random_state=c.SEED)
    d["Split"] = "unused"
    for idx, name in ((tr, "train"), (va, "validation"), (te, "test")):
        d.loc[idx, "Split"] = name
    d["Score_Provenance"] = np.where(d.Split.eq("train"), "training-fitted educational price",
                                    np.where(d.Split.eq("validation"), "model-selection sample", "test prediction after validation selection"))
    x = d[OPTION_FIELDS]
    candidates = {
        "BS only": None,
        "Ridge residual": Pipeline([("prep", c.preprocessor(x)), ("reg", Ridge(alpha=100.))]),
        "RF residual": Pipeline([("prep", c.preprocessor(x, False)), ("reg", RandomForestRegressor(
            n_estimators=90, min_samples_leaf=5, random_state=c.SEED, n_jobs=-1))]),
    }
    validation, pricers = {}, {}
    for name, estimator in candidates.items():
        if estimator is not None:
            estimator.fit(x.iloc[tr], d.Residual.iloc[tr])
        pricer = OptionPricer(name, estimator)
        pricers[name] = pricer
        validation[name] = _pricing_metrics(d.Market_Price.iloc[va], pricer.predict(d.iloc[va]))
    selected = min(validation, key=lambda name: validation[name]["mae"])
    frozen_pricer = pricers[selected]
    test_comparison = {name: _pricing_metrics(d.Market_Price.iloc[te], pricer.predict(d.iloc[te]))
                       for name, pricer in pricers.items()}
    selected_test = dict(test_comparison[selected])
    selected_test.update({"n": len(te), "bs_mae": test_comparison["BS only"]["mae"],
                          "bs_rmse": test_comparison["BS only"]["rmse"]})
    for name, pricer in pricers.items():
        d[{"BS only": "BS_Bounded_Price", "Ridge residual": "Ridge_Residual_Price", "RF residual": "RF_Residual_Price"}[name]] = pricer.predict(d)
    d["Selected_Price"] = frozen_pricer.predict(d)
    d["Selected_Method"] = selected
    d["ML_Price"] = d.Selected_Price  # Compatibility; Selected_Method disambiguates a BS winner.
    columns = ["Option_ID", "Underlying", "Option_Type", "Spot", "Strike", "Time_to_Maturity", "Volatility", "Interest_Rate",
               "Split", "Score_Provenance", "BS_Recomputed", "Black_Scholes_Price", "Market_Price", "Ridge_Residual_Price",
               "RF_Residual_Price", "Selected_Method", "Selected_Price", "ML_Price", "Delta", "Gamma", "Vega", "Vega_Per_1pct",
               "Theta_Per_Day", "Rho_Per_1pct", "No_Arbitrage_Lower_Bound", "No_Arbitrage_Upper_Bound", "Market_Outside_BS_Bounds"]
    d[columns].to_csv(c.OUT / "m10_option_prices_greeks.csv", index=False)
    d.iloc[te][columns].to_csv(c.OUT / "m10_holdout_option_prices.csv", index=False)
    # The benchmark is always persisted, even when no ML residual correction wins.
    joblib.dump(frozen_pricer, c.MODELS / "m10_option_pricer.joblib")
    sample = d.iloc[int(np.argmin(np.abs(d.Spot / d.Strike - 1)))]
    hedge = {
        "Option_ID": int(sample.Option_ID), "type": str(sample.Option_Type),
        "delta_per_unit": float(sample.Delta),
        "underlying_trade_to_delta_neutralize_100_long_options": float(-100 * sample.Delta),
        "gamma_per_unit": float(sample.Gamma), "vega_per_unit": float(sample.Vega),
        "vega_per_1pct_per_option_unit": float(sample.Vega_Per_1pct),
        "theta_per_calendar_day_per_option_unit": float(sample.Theta_Per_Day),
        "rho_per_1pct_per_option_unit": float(sample.Rho_Per_1pct),
        "contract_multiplier_assumed": 1,
        "sign_convention": "Positive underlying trade means buy; negative means sell/short.",
    }
    c.plot_bar(list(test_comparison), [v["mae"] for v in test_comparison.values()],
               "Option pricing test MAE (source price units)", "m10_pricing.png")
    method_config = {
        "selected_method": selected, "quote_observation_date_present": False,
        "lower_bound_formula": "Call max(S-K exp(-rT),0); Put max(K exp(-rT)-S,0)",
        "upper_bound_formula": "Call S; Put K exp(-rT)",
        "price_scope": "European no-dividend options, no model bid-ask spread",
        "greek_units": {"Delta": "underlying units per option unit", "Gamma": "delta change per one price-unit increase",
                        "Vega": "price change per absolute 1.0 volatility change", "Vega_Per_1pct": "price change per 0.01 volatility change",
                        "Theta_Per_Day": "calendar-time decay per day, 365-day convention", "Rho_Per_1pct": "price change per 0.01 interest-rate change"},
    }
    (c.OUT / "m10_pricing_configuration.json").write_text(json.dumps(method_config, indent=2))
    c.results["data_quality"]["nova_options"].update({
        "duplicate_contract_keys": 0,
        "market_quotes_outside_no_dividend_bs_bounds": int(d.Market_Outside_BS_Bounds.sum()),
    })
    c.results["modules"]["10"] = {
        "title": "Derivatives pricing and delta hedge", "rows": len(d),
        "validation": validation, "selected_model": selected, "test": selected_test,
        "test_model_comparison": test_comparison, "hedge_example": hedge,
        "provided_bs_recomputed_mae": float(mean_absolute_error(d.Black_Scholes_Price, d.BS_Recomputed)),
        "market_quotes_outside_bs_bounds": int(d.Market_Outside_BS_Bounds.sum()),
        "market_quotes_outside_bs_bounds_test": int(d.Market_Outside_BS_Bounds.iloc[te].sum()),
        "pricing_configuration": method_config,
        "splits": {"train": len(tr), "validation": len(va), "test": len(te)},
        "artifact": "models/m10_option_pricer.joblib",
        "decision": "Use the validation-selected pricing benchmark for coursework; no tradable arbitrage claim from quote deviations.",
        "assumptions": [
            "European exercise and zero dividends; rates/volatility in decimals; maturity in years; one underlying unit per option.",
            "No quote observation date is supplied. Expiry is not a valid replacement for quote time; the split is cross-sectional.",
            "Negative maturity/volatility and nonpositive spot/strike are errors. Expiry and zero-volatility limits are handled explicitly.",
            "Residual predictions are projected to pointwise no-arbitrage bounds; this is not a complete arbitrage-free volatility surface.",
            "Supplied market quotes outside those bounds are retained and flagged, not silently deleted; bounds assume the chosen contract specification.",
            "Selection uses validation MAE; all test-model errors are diagnostic and do not alter the selected method.",
            "Greeks shown are analytical Black-Scholes Greeks, not sensitivities of the fitted residual model. Dynamic hedging costs and volatility-surface risk are unmodeled.",
            "Full-book outputs carry split/provenance tags; only the separate test rows provide held-out errors. These previously inspected records are a retrospective re-evaluation.",
        ],
    }
    c.save()
