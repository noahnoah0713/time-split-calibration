"""Right-answer checks for the metric functions.

The expected values written here were computed by hand. verify9 to verify12 check
'do the results agree with each other', so if a metric function is wrong outright, every
result passes while being companionably wrong. This file is here to fill that hole.

    python -m unittest discover -s tests -v

It has to be run in an environment with rdkit, xgboost and scikit-learn (conda env pharmml).
"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import _shared as S


class Constants(unittest.TestCase):
    """The whole paper is tied to these four values. If they change quietly, every number moves."""

    def test_values(self):
        self.assertEqual(S.SEED, 42)
        self.assertEqual(S.CUTOFF, 2010)
        self.assertEqual(S.N_BINS, 10)
        self.assertEqual(S.EPS, 1e-6)


class Ece(unittest.TestCase):
    def test_hand_computed(self):
        # 10 bins. Ten 0.05s (actual 0) and ten 0.95s (actual 1).
        # first bin's contribution 0.5 * |0 - 0.05| = 0.025
        # last bin's contribution 0.5 * |1 - 0.95| = 0.025
        y = np.array([0] * 10 + [1] * 10)
        p = np.array([0.05] * 10 + [0.95] * 10)
        self.assertAlmostEqual(S.ece(y, p), 0.05, places=12)

    def test_perfect_calibration_is_zero(self):
        y = np.array([1] * 5 + [0] * 5)
        p = np.full(10, 0.5)
        self.assertAlmostEqual(S.ece(y, p), 0.0, places=12)

    def test_upper_edge_belongs_to_last_bin(self):
        # Only the last bin is closed. If p=1.0 is dropped, ECE is underestimated.
        y = np.array([1, 1, 0, 0])
        p = np.full(4, 1.0)
        self.assertAlmostEqual(S.ece(y, p), 0.5, places=12)


class BinTable(unittest.TestCase):
    def test_empty_bins_are_skipped(self):
        y = np.array([0, 1])
        p = np.array([0.05, 0.95])
        self.assertEqual(len(S.bin_table(y, p)), 2)

    def test_row_contents(self):
        y = np.array([1, 1, 0, 0])
        p = np.full(4, 1.0)
        self.assertEqual(S.bin_table(y, p), [(1.0, 0.5, 4)])


class Murphy(unittest.TestCase):
    """With one predicted value inside a bin, the decomposition has to equal Brier exactly."""

    def setUp(self):
        self.y = np.array([0, 0, 1, 1, 1, 1, 1, 0])
        self.p = np.array([0.05] * 4 + [0.95] * 4)

    def test_identity_matches_brier(self):
        d = S.decompose(self.y, self.p)
        brier = float(np.mean((self.p - self.y) ** 2))
        self.assertAlmostEqual(d["brier_approx"], brier, places=12)
        self.assertAlmostEqual(brier, 0.34, places=12)

    def test_hand_computed_terms(self):
        d = S.decompose(self.y, self.p)
        self.assertAlmostEqual(d["obar"], 0.625, places=12)
        self.assertAlmostEqual(d["uncertainty"], 0.234375, places=12)
        self.assertAlmostEqual(d["resolution"], 0.015625, places=12)
        self.assertAlmostEqual(d["reliability"], 0.12125, places=12)
        self.assertEqual(d["N"], 8)

    def test_decompose_is_bin_table_plus_murphy(self):
        self.assertEqual(
            S.decompose(self.y, self.p),
            S.murphy_decomposition(S.bin_table(self.y, self.p)),
        )


class CalibSlope(unittest.TestCase):
    def test_perfect_calibration_gives_one(self):
        lp = np.linspace(-4, 4, 33)
        pr = 1 / (1 + np.exp(-lp))
        ys, ps = [], []
        for q in pr:
            n1 = int(round(q * 200))
            ys += [1] * n1 + [0] * (200 - n1)
            ps += [q] * 200
        self.assertAlmostEqual(S.calib_slope(np.array(ys), np.array(ps)), 1.0, places=2)

    def test_float32_input_gives_the_identical_answer(self):
        # The defect found on 2026-10-20 and 10-21. XGBoost's predict_proba
        # returns float32. Doing the logit transform in single precision made the same metric
        # part by where it came from. The fix is a float64 cast on the function's first line.
        #
        # The same value is put in as two dtypes. The values are equal, so the answers have to
        # be exactly equal. Without the cast they part at the 1e-9 level - which is why
        # equality is required rather than approximation.
        r = np.random.default_rng(0)
        p32 = r.uniform(0.01, 0.99, 500).astype(np.float32)
        y = (r.uniform(size=500) < p32).astype(int)
        self.assertEqual(S.calib_slope(y, p32), S.calib_slope(y, p32.astype(np.float64)))


class SubsampleToRate(unittest.TestCase):
    def test_hits_the_target_rate(self):
        y = np.array([1] * 10 + [0] * 90)
        idx = np.arange(100)
        sel = S.subsample_to_rate(y, idx, 0.5, np.random.default_rng(S.SEED))
        self.assertAlmostEqual(float(y[sel].mean()), 0.5, places=12)
        self.assertEqual(len(sel), 20)

    def test_returns_input_when_a_class_is_missing(self):
        y = np.zeros(10, dtype=int)
        idx = np.arange(10)
        sel = S.subsample_to_rate(y, idx, 0.5, np.random.default_rng(S.SEED))
        self.assertEqual(list(sel), list(idx))


class TemporalMasks(unittest.TestCase):
    def test_cutoff_year_is_test_side(self):
        import pandas as pd

        df = pd.DataFrame({"approval_year": [2009, 2010, 2011]})
        tr, te = S.temporal_masks(df)
        self.assertEqual(list(tr), [True, False, False])
        self.assertEqual(list(te), [False, True, True])


if __name__ == "__main__":
    unittest.main()
