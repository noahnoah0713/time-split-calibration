"""Checks each of the several copies of the same metric against the right answer.

This repository does not keep its metric functions in one place. ece is defined seven
times, and calib_slope, bin_table and murphy_decomposition three times each. They were
left that way so each analysis script can be run on its own, and whether the copies
disagree is checked by check_determinism.py.

But the copies agreeing does not mean they are right. That check passes even if all
seven are wrong in the same way. So here each copy is matched directly against an answer
computed by hand.

The number of definitions is pinned too. Adding a copy without registering it is caught
here (the expected values come from results/metric_duplicates.csv).
"""

import contextlib
import glob
import io
import os
import re
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))


def _quiet_import(name):
    """An analysis script prints a header when imported. Import it quietly."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        return __import__(name)


# The right answers are the same as in tests/test_metrics.py. They were computed by hand.
Y2 = np.array([0] * 10 + [1] * 10)
P2 = np.array([0.05] * 10 + [0.95] * 10)
ECE2 = 0.05

Y8 = np.array([0, 0, 1, 1, 1, 1, 1, 0])
P8 = np.array([0.05] * 4 + [0.95] * 4)
MURPHY8 = {
    "N": 8,
    "obar": 0.625,
    "uncertainty": 0.234375,
    "resolution": 0.015625,
    "reliability": 0.12125,
    "brier_approx": 0.34,
}

ECE_MODULES = [
    "_shared",
    "baseline_cv",
    "prevalence_control",
    "recalibration",
    "robustness",
    "seed_sensitivity",
    "year_sensitivity",
]
SLOPE_MODULES = ["_shared", "prevalence_control", "robustness"]
BIN_MODULES = ["_shared", "brier_decomposition", "brier_decomposition_cutoff"]
SUBSAMPLE_MODULES = ["_shared", "prevalence_control"]

EXPECTED_COUNTS = {
    "ece": 7,
    "calib_slope": 3,
    "bin_table": 3,
    "murphy_decomposition": 3,
    "subsample_to_rate": 2,
    "ece_mce": 1,
    "calib_slope_intercept": 1,
}


class DefinitionCount(unittest.TestCase):
    def test_counts_match_the_recorded_inventory(self):
        src = sorted(glob.glob(os.path.join(ROOT, "src", "*.py")))
        found = dict.fromkeys(EXPECTED_COUNTS, 0)
        for path in src:
            with io.open(path, encoding="utf-8") as fh:
                text = fh.read()
            for name in found:
                found[name] += len(re.findall(r"^def %s\(" % name, text, re.M))
        self.assertEqual(found, EXPECTED_COUNTS)


class EveryEce(unittest.TestCase):
    def test_each_copy_gives_the_hand_computed_value(self):
        for name in ECE_MODULES:
            with self.subTest(module=name):
                mod = _quiet_import(name)
                self.assertAlmostEqual(mod.ece(Y2, P2), ECE2, places=12)

    def test_each_copy_is_zero_on_perfect_calibration(self):
        y = np.array([1] * 5 + [0] * 5)
        p = np.full(10, 0.5)
        for name in ECE_MODULES:
            with self.subTest(module=name):
                mod = _quiet_import(name)
                self.assertAlmostEqual(mod.ece(y, p), 0.0, places=12)

    def test_the_alias_in_calibration_agrees(self):
        cal = _quiet_import("calibration")
        ece, mce, table = cal.ece_mce(Y2, P2)
        self.assertAlmostEqual(ece, ECE2, places=12)
        self.assertAlmostEqual(mce, 0.05, places=12)
        self.assertEqual(len(table), 2)


class EverySlope(unittest.TestCase):
    def test_each_copy_agrees_on_perfect_calibration(self):
        lp = np.linspace(-4, 4, 33)
        pr = 1 / (1 + np.exp(-lp))
        ys, ps = [], []
        for q in pr:
            n1 = int(round(q * 200))
            ys += [1] * n1 + [0] * (200 - n1)
            ps += [q] * 200
        y, p = np.array(ys), np.array(ps)
        for name in SLOPE_MODULES:
            with self.subTest(module=name):
                mod = _quiet_import(name)
                self.assertAlmostEqual(mod.calib_slope(y, p), 1.0, places=2)

    def test_the_alias_in_calibration_returns_the_same_slope(self):
        r = np.random.default_rng(1)
        p = r.uniform(0.02, 0.98, 400)
        y = (r.uniform(size=400) < p).astype(int)
        shared = _quiet_import("_shared")
        cal = _quiet_import("calibration")
        slope, _intercept = cal.calib_slope_intercept(y, p)
        self.assertAlmostEqual(slope, shared.calib_slope(y, p), places=10)


class Float32Regression(unittest.TestCase):
    """Pins the precision defects found on 10-20 and 10-21 in all four places.

    Putting the same value in as float32 and as float64 has to give exactly the same answer.
    Without widening to float64 before the logit transform they part at the 1e-9 level.
    The tenth defect was missing from the copy list because its name was not calib_slope.
    This check is here to catch them by behaviour rather than by name.
    """

    def setUp(self):
        r = np.random.default_rng(0)
        self.p32 = r.uniform(0.01, 0.99, 500).astype(np.float32)
        self.y = (r.uniform(size=500) < self.p32).astype(int)
        self.p64 = self.p32.astype(np.float64)

    def test_every_calib_slope_copy_is_dtype_insensitive(self):
        for name in SLOPE_MODULES:
            with self.subTest(module=name):
                mod = _quiet_import(name)
                self.assertEqual(
                    mod.calib_slope(self.y, self.p32),
                    mod.calib_slope(self.y, self.p64),
                )

    def test_the_alias_is_dtype_insensitive(self):
        cal = _quiet_import("calibration")
        self.assertEqual(
            cal.calib_slope_intercept(self.y, self.p32),
            cal.calib_slope_intercept(self.y, self.p64),
        )


class EveryDecomposition(unittest.TestCase):
    def test_each_copy_gives_the_hand_computed_terms(self):
        for name in BIN_MODULES:
            with self.subTest(module=name):
                mod = _quiet_import(name)
                d = mod.murphy_decomposition(mod.bin_table(Y8, P8))
                for key, want in MURPHY8.items():
                    self.assertAlmostEqual(d[key], want, places=12, msg=key)

    def test_each_copy_matches_the_brier_score(self):
        brier = float(np.mean((P8 - Y8) ** 2))
        for name in BIN_MODULES:
            with self.subTest(module=name):
                mod = _quiet_import(name)
                d = mod.murphy_decomposition(mod.bin_table(Y8, P8))
                self.assertAlmostEqual(d["brier_approx"], brier, places=12)


class EverySubsample(unittest.TestCase):
    def test_each_copy_hits_the_target_rate(self):
        y = np.array([1] * 10 + [0] * 90)
        idx = np.arange(100)
        for name in SUBSAMPLE_MODULES:
            with self.subTest(module=name):
                mod = _quiet_import(name)
                sel = mod.subsample_to_rate(y, idx, 0.5, np.random.default_rng(42))
                self.assertAlmostEqual(float(y[sel].mean()), 0.5, places=12)
                self.assertEqual(len(sel), 20)

    def test_the_copies_pick_the_same_rows_from_the_same_seed(self):
        y = np.array([1] * 25 + [0] * 75)
        idx = np.arange(100)
        picks = [
            sorted(
                _quiet_import(name)
                .subsample_to_rate(y, idx, 0.4, np.random.default_rng(42))
                .tolist()
            )
            for name in SUBSAMPLE_MODULES
        ]
        self.assertEqual(picks[0], picks[1])


if __name__ == "__main__":
    unittest.main()
