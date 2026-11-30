"""Unit tests for conformal methods, metrics, and forecasters."""
import unittest
import numpy as np

from conformal.split import split_conformal, conformal_quantile
from conformal.aci import aci
from conformal.oracle import oracle_split
from conformal.cqr import cqr_scores, cqr_quantile, split_cqr, aci_cqr
from metrics.coverage import (
    recovery_time_from_trough,
    width_instability,
    capped_widths,
    mean_width_capped,
    finite_coverage,
)
from models.gru import GRUForecaster
from models.mlp import MLPForecaster
from models.lstm_cqr import LSTMQuantileForecaster
from data.synthetic import generate_ar1
from data.splits import chronological_split, make_windows


class TestConformalMethods(unittest.TestCase):
    def test_aci_gamma_zero_matches_split_conformal(self):
        rng = np.random.default_rng(0)
        cal = np.abs(rng.normal(size=100))
        preds = rng.normal(size=50)
        y = preds + rng.normal(scale=1.5, size=50)
        lo_s, hi_s = split_conformal(preds, cal, alpha=0.1)
        lo_a, hi_a, alphas = aci(preds, y, cal, alpha=0.1, gamma=0.0)
        np.testing.assert_allclose(lo_a, lo_s)
        np.testing.assert_allclose(hi_a, hi_s)
        np.testing.assert_allclose(alphas, 0.1)

    def test_aci_cqr_gamma_zero_matches_split_cqr(self):
        rng = np.random.default_rng(1)
        cal = rng.normal(size=100)
        q_lo = rng.normal(loc=-1.0, size=50)
        q_hi = q_lo + rng.uniform(1.0, 3.0, size=50)
        y = rng.normal(size=50)
        lo_s, hi_s = split_cqr(q_lo, q_hi, cal, alpha=0.1)
        lo_a, hi_a, alphas = aci_cqr(q_lo, q_hi, y, cal, alpha=0.1, gamma=0.0)
        np.testing.assert_allclose(lo_a, lo_s)
        np.testing.assert_allclose(hi_a, hi_s)
        np.testing.assert_allclose(alphas, 0.1)

    def test_cqr_scores_and_quantile_bounds(self):
        q_lo = np.array([1.0, 2.0, 5.0])
        q_hi = np.array([3.0, 4.0, 7.0])
        y = np.array([2.0, 0.5, 8.5])
        scores = cqr_scores(q_lo, q_hi, y)
        np.testing.assert_allclose(scores, [-1.0, 1.5, 1.5])
        self.assertEqual(cqr_quantile(scores, 0.0), np.inf)
        self.assertEqual(cqr_quantile(scores, 1.0), -np.inf)

    def test_oracle_split_pre_and_post_shift(self):
        cal = np.full(19, 1.0)
        preds = np.zeros(6)
        y = np.array([0.5, 0.5, 3.0, 3.0, 3.0, 3.0])
        lo, hi = oracle_split(preds, y, cal, shift_idx=2, alpha=0.1)
        q_pre = conformal_quantile(cal, 0.1)
        np.testing.assert_allclose(lo[:2], -q_pre)
        np.testing.assert_allclose(hi[:2], q_pre)
        np.testing.assert_allclose(lo[2:], -3.0)
        np.testing.assert_allclose(hi[2:], 3.0)


class TestMetrics(unittest.TestCase):
    def test_recovery_time_from_trough_never_dips(self):
        rc = np.array([0.50, 0.90, 0.92, 0.88, 0.95])
        self.assertEqual(recovery_time_from_trough(rc, shift_idx=1, threshold=0.88, hold=2), 0)

    def test_recovery_time_from_trough_never_recovers(self):
        rc = np.array([0.90, 0.85, 0.70, 0.89, 0.80])
        self.assertIsNone(recovery_time_from_trough(rc, shift_idx=1, threshold=0.88, hold=2))

    def test_recovery_time_from_trough_simple_case(self):
        rc = np.array([0.95, np.nan, 0.85, 0.60, 0.75, 0.88, 0.90, 0.91])
        self.assertEqual(recovery_time_from_trough(rc, shift_idx=1, threshold=0.88, hold=3), 2)

    def test_width_instability_with_infinite_width(self):
        lo = np.array([0.0, 0.0, -np.inf, 0.0, 0.0])
        hi = np.array([1.0, 3.0, np.inf, 5.0, 1.0])
        stats = width_instability(lo, hi)
        self.assertAlmostEqual(stats["width_std"], np.sqrt(2.75))
        self.assertAlmostEqual(stats["width_tv"], 3.0)
        self.assertAlmostEqual(stats["frac_infinite"], 0.2)

    def test_capped_widths_and_mean_width_capped(self):
        cal = np.array([1.0, 2.5, 4.0])  # max = 4.0 -> default cap = 8.0
        lo = np.array([0.0, -np.inf, 1.0, np.inf])
        hi = np.array([2.0, np.inf, 4.0, -np.inf])
        cw = capped_widths(lo, hi, cal)
        np.testing.assert_allclose(cw, [2.0, 8.0, 3.0, 8.0])
        self.assertAlmostEqual(mean_width_capped(lo, hi, cal), 5.25)

        per_step_cap = np.array([10.0, 6.0, 10.0, 10.0])
        cw_custom = capped_widths(lo, hi, cal, cap=per_step_cap)
        np.testing.assert_allclose(cw_custom, [2.0, 6.0, 3.0, 10.0])
        self.assertAlmostEqual(mean_width_capped(lo, hi, cal, cap=per_step_cap), 5.25)

    def test_finite_coverage_ignores_infinite_intervals(self):
        y = np.array([1.0, 100.0, 5.0, 0.0])
        lo = np.array([0.0, -np.inf, 0.0, np.inf])
        hi = np.array([2.0, np.inf, 2.0, -np.inf])
        # finite indices are 0 (hit: 1.0 in [0, 2]) and 2 (miss: 5.0 not in [0, 2])
        self.assertAlmostEqual(finite_coverage(y, lo, hi), 0.5)
        self.assertTrue(np.isnan(finite_coverage(y[[1, 3]], lo[[1, 3]], hi[[1, 3]])))


class TestForecasters(unittest.TestCase):
    def test_forecasters_fit_and_predict_shapes(self):
        series, _ = generate_ar1(n=300, seed=0)
        a, b = chronological_split(len(series))
        X, y = make_windows(series, L=24)
        idx = np.arange(24, len(series))
        tr, te = idx < a, idx >= b

        for cls in (GRUForecaster, MLPForecaster):
            m = cls(epochs=1, seed=0).fit(X[tr], y[tr])
            p = m.predict(X[te])
            self.assertEqual(p.shape, y[te].shape)
            self.assertTrue(np.all(np.isfinite(p)))

        qm = LSTMQuantileForecaster(epochs=1, seed=0).fit(X[tr], y[tr])
        q_lo, q_hi = qm.predict_interval(X[te])
        mid = qm.predict(X[te])
        self.assertEqual(q_lo.shape, y[te].shape)
        self.assertEqual(q_hi.shape, y[te].shape)
        self.assertEqual(mid.shape, y[te].shape)
        self.assertTrue(np.all(q_lo <= q_hi))
        np.testing.assert_allclose(mid, (q_lo + q_hi) / 2)


if __name__ == "__main__":
    unittest.main()
