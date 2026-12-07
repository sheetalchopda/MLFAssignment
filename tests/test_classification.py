"""Independent validation and finance tests for reviewed binary modules.

These cases target consequential failure modes rather than reproducing model
implementation details: tied cost thresholds, OOF label exclusion, financial
cash-flow timing, and explanation output scale.
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT = Path(__file__).resolve().parents[1]
SRC = PROJECT / "src"
sys.path.insert(0, str(SRC))

from ml_utils import (
    binary_metrics, ecl_values, honest_cohort_scores, linear_logodds_shap,
    operational_cost, optimal_cost_threshold, scenario_npv, stratified_split,
    validate_splits, whole_date_split,
)


class CostThresholdTests(unittest.TestCase):
    def test_equal_scores_are_an_indivisible_alert_group(self):
        y = np.array([1, 0, 1, 0])
        score = np.array([.9, .8, .8, .1])
        threshold, table = optimal_cost_threshold(y, score, miss_cost=10, false_cost=3)
        self.assertEqual(threshold, .8)
        self.assertEqual(operational_cost(y, score, threshold, 10, 3), 3)
        # There is no score cutoff that alerts only two of these records.
        self.assertEqual(table.alerts.tolist(), [0, 1, 3, 4])

    def test_never_alert_is_explicitly_considered(self):
        y, score = [0, 1, 0], [1., .8, .7]
        threshold, _ = optimal_cost_threshold(y, score, miss_cost=1, false_cost=5)
        self.assertGreater(threshold, 1.)
        self.assertEqual(operational_cost(y, score, threshold, 1, 5), 1.)
        self.assertEqual(binary_metrics(y, score, threshold)["alerts"], 0)

    def test_all_alerts_can_be_optimal(self):
        y, score = [1, 0], [.1, .9]
        threshold, _ = optimal_cost_threshold(y, score, miss_cost=10, false_cost=1)
        self.assertEqual(threshold, .1)
        self.assertEqual(operational_cost(y, score, threshold, 10, 1), 1.)

    def test_cost_tie_prefers_fewer_alerts(self):
        y, score = [0, 1], [.9, .8]
        threshold, _ = optimal_cost_threshold(y, score, miss_cost=10, false_cost=10)
        self.assertGreater(threshold, .9)
        self.assertEqual(operational_cost(y, score, threshold, 10, 10), 10.)

    def test_constant_scores_cannot_separate_classes(self):
        y, score = [1, 0, 0, 0], [.3, .3, .3, .3]
        threshold, table = optimal_cost_threshold(y, score, miss_cost=10, false_cost=3)
        self.assertEqual(table.alerts.tolist(), [0, 4])
        self.assertEqual(threshold, .3)
        self.assertEqual(operational_cost(y, score, threshold, 10, 3), 9.)

    def test_operational_cost_matches_hand_confusion_matrix(self):
        y, score = [1, 0, 0, 1, 0], [.8, .9, .1, .2, .3]
        metrics = binary_metrics(y, score, .5)
        self.assertEqual(metrics["confusion"], {"tn": 2, "fp": 1, "fn": 1, "tp": 1})
        self.assertEqual(operational_cost(y, score, .5), 10500.)

    def test_exact_search_matches_exhaustive_threshold_enumeration(self):
        rng = np.random.default_rng(7)
        for _ in range(10):
            y = rng.integers(0, 2, 30)
            score = rng.integers(0, 6, 30) / 5
            chosen, _ = optimal_cost_threshold(y, score, miss_cost=17, false_cost=4)
            cutoffs = np.r_[np.nextafter(score.max(), np.inf), np.unique(score)]
            reference = []
            for cutoff in cutoffs:
                selected = score >= cutoff
                cost = 17*np.sum((y == 1) & ~selected) + 4*np.sum((y == 0) & selected)
                reference.append((cost, int(selected.sum())))
            result = (operational_cost(y, score, chosen, 17, 4), int((score >= chosen).sum()))
            self.assertEqual(result, min(reference))

    def test_invalid_threshold_labels_and_scores_raise(self):
        for labels, scores in [([0, .5, 1], [.1, .2, .3]), ([0, 2, 1], [.1, .2, .3]),
                               ([0, 1], [-.1, .8]), ([0, 1], [.1, 1.2]),
                               ([0, 1], [.1, np.nan])]:
            with self.subTest(labels=labels, scores=scores):
                with self.assertRaises(ValueError):
                    optimal_cost_threshold(labels, scores)

    def test_metrics_reject_fractional_or_missing_labels_before_casting(self):
        for labels in ([0, .5, 1], [0, 2, 1], [0, np.nan, 1]):
            with self.subTest(labels=labels):
                with self.assertRaises(ValueError):
                    binary_metrics(labels, [.1, .2, .3])

    def test_one_class_evaluation_has_no_fabricated_auc(self):
        m = binary_metrics([0, 0], [.1, .3])
        self.assertIsNone(m["roc_auc"])
        self.assertEqual(m["average_precision"], 0)
        self.assertEqual(m["positive_count"], 0)


class FinancialTranslationTests(unittest.TestCase):
    def test_failure_salvage_is_discounted_from_year_three(self):
        success, failure, expected = scenario_npv(
            np.array([100.]), np.array([[50., 60., 70.]]), np.array([10.]),
            np.array([.1]), np.array([.8]), salvage=.35)
        hand_success = 40/1.1 + 50/(1.1**2) + 60/(1.1**3) - 100
        hand_failure = -100 + 35/(1.1**3)
        self.assertAlmostEqual(success[0], hand_success, places=12)
        self.assertAlmostEqual(failure[0], hand_failure, places=12)
        self.assertAlmostEqual(expected[0], .8*hand_success + .2*hand_failure, places=12)
        self.assertLess(failure[0], -65.)

    def test_probability_endpoints_choose_the_correct_scenario(self):
        success, failure, expected = scenario_npv(
            [100., 100.], [[50., 60., 70.], [50., 60., 70.]],
            [10., 10.], [.1, .1], [0., 1.])
        self.assertEqual(expected[0], failure[0])
        self.assertEqual(expected[1], success[1])

    def test_nonfinite_npv_assumptions_are_rejected(self):
        fields = dict(investment=[100.], revenues=[[50., 60., 70.]], annual_cost=[10.],
                      discount=[.1], success_probability=[.8])
        for key in fields:
            bad = {name: np.asarray(value, dtype=float).copy() for name, value in fields.items()}
            bad[key].flat[0] = np.nan
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    scenario_npv(**bad)

    def test_ecl_respects_probability_and_lgd_policy_bounds(self):
        lgd, loss = ecl_values([0., 1., .2], [100., 100., 100.], [0., 1000., 50.])
        np.testing.assert_allclose(lgd, [.9, .1, .65])
        np.testing.assert_allclose(loss, [0., 10., 13.])

    def test_higher_recovery_cannot_increase_ecl(self):
        args = ([.2, .4, .6], [100., 200., 300.], [80., 180., 20.])
        _, low_recovery_loss = ecl_values(*args, recovery=.5)
        _, high_recovery_loss = ecl_values(*args, recovery=.9)
        self.assertTrue(np.all(high_recovery_loss <= low_recovery_loss))

    def test_invalid_exposures_probabilities_and_collateral_raise(self):
        for args in [([1.1], [100.], [50.]), ([.2], [0.], [50.]),
                     ([.2], [100.], [-1.]), ([np.nan], [100.], [50.])]:
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    ecl_values(*args)


class MemorizingClassifier(ClassifierMixin, BaseEstimator):
    """An estimator exposing row reuse, rather than a realistic predictive model."""
    def fit(self, x, y):
        self.labels_ = dict(zip(x["row_id"].to_numpy(), np.asarray(y)))
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = x.shape[1]
        return self

    def predict_proba(self, x):
        p = np.array([(.99 if self.labels_[idx] else .01) if idx in self.labels_ else .123
                      for idx in x["row_id"].to_numpy()])
        return np.c_[1-p, p]

    def predict(self, x):
        return (self.predict_proba(x)[:, 1] >= .5).astype(int)


class SplitAndExplanationTests(unittest.TestCase):
    def setUp(self):
        self.x = pd.DataFrame({"row_id": np.arange(60)})
        self.y = pd.Series(np.tile([0, 1], 30))
        self.tr, self.va, self.te = np.arange(36), np.arange(36, 48), np.arange(48, 60)

    def test_stratified_splits_cover_each_source_row_once(self):
        tr, va, te = stratified_split(self.y, 42)
        np.testing.assert_array_equal(np.sort(np.r_[tr, va, te]), np.arange(60))
        validate_splits(tr, va, te)
        self.assertEqual([len(tr), len(va), len(te)], [36, 12, 12])

    def test_whole_date_split_never_places_same_day_in_two_partitions(self):
        times = pd.Series(pd.date_range("2026-01-01", periods=240, freq="h"))
        partitions = whole_date_split(times)
        sets = [set(times.iloc[ix].dt.date) for ix in partitions]
        for i in range(3):
            for j in range(i+1, 3):
                self.assertFalse(sets[i] & sets[j])
        self.assertLess(max(sets[0]), min(sets[1]))
        self.assertLess(max(sets[1]), min(sets[2]))

    def test_cross_fitted_training_scores_never_use_own_row_label(self):
        estimator = MemorizingClassifier().fit(self.x.iloc[self.tr], self.y.iloc[self.tr])
        scores, provenance, folds = honest_cohort_scores(
            estimator, self.x, self.y, self.tr, self.va, self.te, seed=42)
        np.testing.assert_allclose(scores, .123)
        self.assertEqual(set(provenance[self.tr]), {"training_cross_fit"})
        self.assertEqual(set(provenance[self.va]), {"validation_selection"})
        self.assertEqual(set(provenance[self.te]), {"test_evaluation"})
        self.assertEqual(set(folds[self.tr]), {0, 1, 2})
        self.assertTrue((folds[self.va] == -1).all())
        self.assertTrue((folds[self.te] == -1).all())

    def test_overlapping_cross_fit_partitions_raise(self):
        estimator = MemorizingClassifier().fit(self.x.iloc[self.tr], self.y.iloc[self.tr])
        with self.assertRaises(ValueError):
            honest_cohort_scores(estimator, self.x, self.y, self.tr,
                                 np.r_[self.va, self.te[0]], self.te)

    def test_incomplete_cross_fit_partition_coverage_raises(self):
        estimator = MemorizingClassifier().fit(self.x.iloc[self.tr], self.y.iloc[self.tr])
        with self.assertRaises(ValueError):
            honest_cohort_scores(estimator, self.x, self.y, self.tr, self.va, self.te[:-1])

    def test_logistic_shap_uses_selected_coefficients_and_logodds(self):
        train = pd.DataFrame({"a": [1., 2., 4., 8.], "b": [2., -1., 2., -1.]})
        prep = ColumnTransformer([("numbers", StandardScaler(), ["a", "b"])])
        pipe = Pipeline([("prep", prep), ("clf", LogisticRegression())]).fit(train, [0, 0, 1, 1])
        # Force a known linear decision rule so the reference is analytical.
        pipe.named_steps["clf"].coef_ = np.array([[2., -.5]])
        pipe.named_steps["clf"].intercept_ = np.array([.25])
        samples = pd.DataFrame({"a": [5., 2.], "b": [2., -1.]})
        phi, baseline, names, error = linear_logodds_shap(pipe, train.iloc[:2], samples)
        std_a = np.sqrt(7.1875)
        reference = np.array([[2*(5.-1.5)/std_a, -.5], [2*(2.-1.5)/std_a, .5]])
        reference_base = .25 + 2*(1.5-3.75)/std_a
        np.testing.assert_allclose(phi, reference, atol=1e-12)
        self.assertAlmostEqual(baseline, reference_base, places=12)
        np.testing.assert_allclose(baseline + phi.sum(axis=1), pipe.decision_function(samples), atol=1e-12)
        self.assertLess(error, 1e-10)
        self.assertEqual(names, ["numbers__a", "numbers__b"])


class ArtifactAndImportTests(unittest.TestCase):
    def test_import_does_not_create_project_output_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src").mkdir()
            shutil.copy2(SRC / "run_analysis.py", root / "src/run_analysis.py")
            code = "import run_analysis; from pathlib import Path; assert not run_analysis.results; assert not any((Path.cwd()/v).exists() for v in ['outputs','charts','models'])"
            env = os.environ.copy()
            env["PYTHONPATH"] = str(root / "src")
            completed = subprocess.run([sys.executable, "-B", "-c", code], cwd=root, env=env,
                                       capture_output=True, text=True, timeout=60)
            self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_custom_option_pricer_loads_in_a_clean_interpreter(self):
        from risk_modules import OptionPricer
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp) / "pricer.joblib"
            joblib.dump(OptionPricer(), artifact)
            code = "import joblib,pandas as pd,sys; p=joblib.load(sys.argv[1]); assert p.__class__.__module__=='risk_modules'; x=pd.DataFrame({'Spot':[100.],'Strike':[100.],'Time_to_Maturity':[1.],'Volatility':[.2],'Interest_Rate':[.05],'Option_Type':['Call']}); assert abs(p.predict(x)[0]-10.450583572185565)<1e-10"
            env = os.environ.copy()
            env["PYTHONPATH"] = str(SRC)
            completed = subprocess.run([sys.executable, "-B", "-c", code, str(artifact)], cwd=tmp,
                                       env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(completed.returncode, 0, completed.stderr)


if __name__ == "__main__":
    unittest.main()
