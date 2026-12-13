"""Property checks on the modelling side - pinning the contract rather than the numbers.

Unlike the metric functions, the output of featurize and make_model changes value with the
library version (rdkit's descriptor implementation, the boosting library's numeric path).
So no particular value is pinned here; only what has to hold whatever the version does -
shape, dtype, the same output for the same input, and the same predictions for the same seed.

rdkit, xgboost and scikit-learn are needed. CI's tests job installs from
requirements.txt and then runs this file.
"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import _shared as S

# Small, distinct molecules. The contract is what is checked rather than the values, so 10 is enough.
SMILES = [
    "CCO",
    "CC(=O)Oc1ccccc1C(=O)O",
    "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",
    "c1ccccc1",
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "ClCCl",
    "CC(=O)Nc1ccc(O)cc1",
    "OC(=O)c1ccccc1O",
    "CCN(CC)CC",
    "C1CCNCC1",
]
Y = np.array([0, 1, 0, 1, 1, 0, 1, 0, 1, 0])


class Featurize(unittest.TestCase):
    def setUp(self):
        self.X = S.featurize(SMILES)

    def test_shape_is_fingerprint_plus_six_descriptors(self):
        self.assertEqual(self.X.shape, (len(SMILES), 2048 + 6))

    def test_fingerprint_block_is_binary(self):
        fp = self.X[:, :2048]
        self.assertTrue(np.isin(fp, (0.0, 1.0)).all())
        self.assertGreater(fp.sum(), 0)

    def test_descriptor_block_is_finite(self):
        self.assertTrue(np.isfinite(self.X[:, -6:]).all())

    def test_molecular_weight_column_is_ordered_as_documented(self):
        # The last six columns are MolWt, MolLogP, TPSA, HDonors, HAcceptors, RotB in that order.
        # All that is checked is that ethanol (46) is lighter than ibuprofen (206) - which holds
        # whatever the implementation, and breaks if the column order is swapped.
        mw = self.X[:, -6]
        self.assertLess(mw[0], mw[4])
        self.assertLess(mw[0], 60)

    def test_same_input_gives_the_same_matrix(self):
        self.assertTrue(np.array_equal(self.X, S.featurize(SMILES)))

    def test_row_order_follows_input_order(self):
        rev = S.featurize(list(reversed(SMILES)))
        self.assertTrue(np.array_equal(self.X, rev[::-1]))


class Models(unittest.TestCase):
    def test_same_seed_gives_identical_predictions(self):
        X = S.featurize(SMILES)
        a = S.make_model().fit(X, Y).predict_proba(X)[:, 1]
        b = S.make_model().fit(X, Y).predict_proba(X)[:, 1]
        self.assertTrue(np.array_equal(a, b))

    def test_the_grid_always_holds_the_three_core_models(self):
        g = S.grid_models()
        for name in ("XGBoost", "RandomForest", "LogisticReg"):
            self.assertIn(name, g)

    def test_lightgbm_is_in_the_grid_exactly_when_it_is_installed(self):
        # grid_models() quietly returns only 3 models when lightgbm is absent. The grid
        # then becomes 24 cells rather than 32, and verify11 compares two files against
        # each other, so it does not notice when both sides shrink together. The paper's numbers
        # come from a 4-model grid, so this condition is pinned visibly.
        import importlib.util

        has = importlib.util.find_spec("lightgbm") is not None
        self.assertEqual("LightGBM" in S.grid_models(), has)
        if not has:
            self.skipTest("lightgbm is absent - the grid shrinks to 24 cells")

    def test_deterministic_forest_repeats_itself(self):
        X = S.featurize(SMILES)
        rf = S.grid_models()["RandomForest"]
        a = rf().fit(X, Y).predict_proba(X)[:, 1]
        b = rf().fit(X, Y).predict_proba(X)[:, 1]
        self.assertTrue(np.array_equal(a, b))

    def test_probabilities_stay_in_range(self):
        X = S.featurize(SMILES)
        p = S.make_model().fit(X, Y).predict_proba(X)[:, 1]
        self.assertTrue(((p >= 0) & (p <= 1)).all())


class SplitLogic(unittest.TestCase):
    def test_the_cutoff_year_goes_to_the_test_side(self):
        import pandas as pd

        df = pd.DataFrame({"approval_year": [S.CUTOFF - 1, S.CUTOFF, S.CUTOFF + 1]})
        tr, te = S.temporal_masks(df)
        self.assertEqual(list(tr), [True, False, False])

    def test_the_two_sides_never_share_a_row(self):
        import pandas as pd

        df = pd.DataFrame({"approval_year": [1990, 2005, 2010, 2020]})
        tr, te = S.temporal_masks(df)
        self.assertEqual(int((tr & te).sum()), 0)
        self.assertEqual(int((tr | te).sum()), len(df))


if __name__ == "__main__":
    unittest.main()
