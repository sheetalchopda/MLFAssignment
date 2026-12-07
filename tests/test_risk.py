"""Financial invariants and edge cases for the reviewed risk modules."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from risk_modules import (
    black_scholes_greeks, bs_calc, event_returns, hft_signals,
    option_bounds, select_hft_policy, OptionPricer,
)


class BlackScholesTests(unittest.TestCase):
    def test_reference_price_and_put_call_parity(self):
        call = black_scholes_greeks([100.], [100.], [1.], [.05], [.2], [True])
        put = black_scholes_greeks([100.], [100.], [1.], [.05], [.2], [False])
        self.assertAlmostEqual(call["price"][0], 10.450583572185565, places=10)
        self.assertAlmostEqual(put["price"][0], 5.573526022256971, places=10)
        self.assertAlmostEqual(float(call["price"][0] - put["price"][0]), 100 - 100 * np.exp(-.05), places=10)

    def test_scalar_broadcast_and_compatibility_wrapper(self):
        out = bs_calc(100., 100., 1., .05, .2, True)
        self.assertEqual(len(out), 4)
        self.assertAlmostEqual(float(out[0]), 10.450583572185565, places=10)
        out2 = black_scholes_greeks([90., 100., 110.], 100., 1., .05, .2, True)
        self.assertEqual(out2["price"].shape, (3,))

    def test_greeks_against_finite_differences(self):
        s, k, maturity, rate, vol = 103., 100., .75, .03, .28
        h = 1e-4
        for is_call in (True, False):
            def price(s0=s, t0=maturity, r0=rate, v0=vol):
                return float(black_scholes_greeks([s0], [k], [t0], [r0], [v0], [is_call])["price"][0])
            g = black_scholes_greeks([s], [k], [maturity], [rate], [vol], [is_call])
            self.assertAlmostEqual(g["delta"][0], (price(s+h)-price(s-h))/(2*h), places=7)
            self.assertAlmostEqual(g["gamma"][0], (price(s+.01)-2*price()+price(s-.01))/(.01**2), places=6)
            self.assertAlmostEqual(g["vega"][0], (price(v0=vol+h)-price(v0=vol-h))/(2*h), places=5)
            self.assertAlmostEqual(g["rho"][0], (price(r0=rate+h)-price(r0=rate-h))/(2*h), places=5)
            self.assertAlmostEqual(g["theta_per_year"][0], -(price(t0=maturity+h)-price(t0=maturity-h))/(2*h), places=5)
            self.assertAlmostEqual(g["vega_per_1pct"][0], g["vega"][0]/100., places=12)
            self.assertAlmostEqual(g["rho_per_1pct"][0], g["rho"][0]/100., places=12)

    def test_expired_prices_and_atm_convention(self):
        g = black_scholes_greeks([90., 100., 110.], 100., 0., .05, .2, True)
        np.testing.assert_allclose(g["price"], [0., 0., 10.])
        np.testing.assert_allclose(g["delta"], [0., .5, 1.])
        self.assertTrue(np.isnan(g["gamma"][1]))
        self.assertTrue(np.isnan(g["theta_per_year"]).all())
        np.testing.assert_allclose(g["vega"], 0)

    def test_zero_volatility_uses_discounted_intrinsic_value(self):
        g = black_scholes_greeks([100., 100.], 100., 1., .05, 0., [True, False])
        np.testing.assert_allclose(g["price"], [100-100*np.exp(-.05), 0], atol=1e-12)
        np.testing.assert_allclose(g["delta"], [1, 0])
        np.testing.assert_allclose(g["gamma"], 0)
        np.testing.assert_allclose(g["vega"], 0)

    def test_invalid_financial_domains_raise(self):
        for changed in ({"s": 0}, {"k": -1}, {"t": -.01}, {"v": -.001}, {"r": np.nan}):
            a = {"s": 100., "k": 100., "t": 1., "r": .05, "v": .2}
            a.update(changed)
            with self.assertRaises(ValueError):
                bs_calc([a["s"]], [a["k"]], [a["t"]], [a["r"]], [a["v"]], [True])

    def test_negative_rates_are_valid_and_prices_within_bounds(self):
        s = np.array([50., 100., 200.])
        for call in (True, False):
            g = black_scholes_greeks(s, 100., 1., -.03, .3, call)
            low, high = option_bounds(s, 100., 1., -.03, call)
            self.assertTrue((g["price"] >= low-1e-12).all())
            self.assertTrue((g["price"] <= high+1e-12).all())

    def test_saved_pricer_recomputes_bs_instead_of_trusting_price_column(self):
        frame = pd.DataFrame({"Underlying": ["EXAMPLE"], "Option_Type": ["Call"],
                              "Spot": [100.], "Strike": [100.], "Time_to_Maturity": [1.],
                              "Interest_Rate": [.05], "Volatility": [.2], "BS_Recomputed": [1e9]})
        self.assertAlmostEqual(OptionPricer().predict(frame)[0], 10.450583572185565, places=10)


class HFTPolicyTests(unittest.TestCase):
    def test_abstention_has_no_cost_and_ties_do_not_trade(self):
        p = np.array([[.1, .1, .8], [.8, .1, .1], [.45, .1, .45]])
        signals = hft_signals(p, ["DOWN", "FLAT", "UP"], .4)
        np.testing.assert_array_equal(signals, [1, -1, 0])
        net = event_returns(signals, [.001, -.001, .2], [.0002, .0002, .0002], 1.)
        np.testing.assert_allclose(net, [.0007, .0007, 0])
        np.testing.assert_array_equal(hft_signals(p, ["DOWN", "FLAT", "UP"], None), [0, 0, 0])

    def test_no_trade_wins_when_all_candidate_economics_are_negative(self):
        p = np.tile([.05, .05, .9], (120, 1))
        threshold, trials = select_hft_policy(p, ["DOWN", "FLAT", "UP"],
                                              np.zeros(120), np.full(120, .0002),
                                              np.repeat([1, 2, 3, 4], 30), min_signals=10)
        self.assertIsNone(threshold)
        self.assertEqual(trials["no_trade"]["mean_daily_proxy_per_observed_event"], 0)

    def test_positive_validated_candidate_can_beat_abstention(self):
        p = np.tile([.05, .05, .9], (120, 1))
        threshold, trials = select_hft_policy(p, ["DOWN", "FLAT", "UP"],
                                              np.full(120, .001), np.full(120, .0002),
                                              np.repeat([1, 2, 3, 4], 30), min_signals=10)
        self.assertIsNotNone(threshold)
        self.assertGreater(trials[f"{threshold:.2f}"]["mean_daily_proxy_per_observed_event"], 0)

    def test_invalid_probability_and_fee_inputs_raise(self):
        with self.assertRaises(ValueError):
            hft_signals([[.2, .2, .2]], ["DOWN", "FLAT", "UP"], .4)
        with self.assertRaises(ValueError):
            event_returns([1], [.1], [-.1])


if __name__ == "__main__":
    unittest.main()
