"""Regression tests for leakage boundaries and portfolio/treasury accounting."""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from market_modules import (RebalanceEvent, delayed_forward_return, hold_without_rebalancing,
                            performance, purge_split_dates, rebalance_after_cost,
                            simulate_schedule, solve_weights, stressed_coverage)


class MarketAccountingTests(unittest.TestCase):
    def test_buy_hold_drift_is_not_free_daily_rebalancing(self):
        # The first stock doubles then returns to its starting price. Fixed
        # shares must finish unchanged; free constant-weight rebalancing would
        # misleadingly produce +12.5% on this same round trip.
        r, end = hold_without_rebalancing(np.array([.5, .5]), np.array([[1., 0.], [-.5, 0.]]))
        self.assertAlmostEqual(float(np.prod(1+r)), 1., places=12)
        np.testing.assert_allclose(end, [.5, .5])
        self.assertNotAlmostEqual(float(np.prod(1+r)), 1.5*.75)

    def test_initial_fee_is_self_financing(self):
        alpha, turnover = rebalance_after_cost(np.zeros(2), np.array([.5, .5]), .01)
        self.assertAlmostEqual(alpha, 1/1.01, places=12)
        self.assertAlmostEqual(alpha+.01*turnover, 1., places=12)
        # Charging fees on a full unit after investing it spends nonexistent cash.
        self.assertNotAlmostEqual(alpha, .99, places=8)

    def test_turnover_uses_drifted_positions(self):
        _, drifted = hold_without_rebalancing(np.array([.5, .5]), np.array([[1., 0.]]))
        alpha, turnover = rebalance_after_cost(drifted, np.array([.5, .5]), 0.)
        self.assertAlmostEqual(alpha, 1.)
        self.assertAlmostEqual(turnover, 1/3)
        a2, t2 = rebalance_after_cost(drifted, np.array([.5, .5]), .001)
        self.assertAlmostEqual(a2+.001*t2, 1., places=12)

    def test_delayed_label_uses_execution_close(self):
        prices = pd.Series([100., 110., 121., 133.1, 146.41, 161.051, 177.1561, 194.87171])
        labels = delayed_forward_return(prices)
        self.assertAlmostEqual(labels.iloc[0], prices.iloc[6]/prices.iloc[1]-1)
        self.assertNotAlmostEqual(labels.iloc[0], prices.iloc[6]/prices.iloc[0]-1)
        self.assertTrue(labels.iloc[-6:].isna().all())

    def test_purge_excludes_boundary_observations_from_labels(self):
        dates = pd.date_range("2024-01-01", periods=100, freq="B").to_numpy()
        split = purge_split_dates(dates)
        positions = {day: i for i, day in enumerate(dates)}
        self.assertLess(positions[split["train"][-1]]+6, positions[split["validation"][0]])
        self.assertLess(positions[split["validation"][-1]]+6, positions[split["test"][0]])

    def test_drawdown_includes_original_capital(self):
        perf = performance(np.array([-.10, .02]), 0)
        self.assertAlmostEqual(perf["max_drawdown"], -.10)

    def test_constant_prices_lose_only_documented_entry_and_exit_fees(self):
        panel = pd.DataFrame({"A": [100.]*5, "B": [200.]*5}, index=pd.date_range("2024-01-01", periods=5))
        event = RebalanceEvent(0, 1, 4, np.array([.5, .5]))
        r, _, _ = simulate_schedule(panel, [event], 100., liquidate=True)
        self.assertAlmostEqual(float(np.prod(1+r)), (1/1.01)*.99, places=12)
        self.assertEqual(len(r), 3)
        self.assertEqual(r.index[0], panel.index[2])

    def test_optimizer_rejects_infeasible_caps_and_returns_feasible_weights(self):
        with self.assertRaises(ValueError):
            solve_weights(np.zeros(2), np.eye(2), cap=.35)
        w, status = solve_weights(np.array([.1, .0, -.05, .02]), np.eye(4)*.01, cap=.35)
        self.assertAlmostEqual(float(w.sum()), 1.)
        self.assertGreaterEqual(float(w.min()), 0.)
        self.assertLessEqual(float(w.max()), .35+1e-7)

    def test_coverage_is_undefined_when_no_funding_need(self):
        coverage, positive = stressed_coverage(np.array([100., 100., 100.]), np.array([-5., 0., 25.]))
        self.assertTrue(np.isnan(coverage[0]))
        self.assertTrue(np.isnan(coverage[1]))
        self.assertEqual(coverage[2], 4.)
        np.testing.assert_array_equal(positive, [False, False, True])


if __name__ == "__main__":
    unittest.main()
