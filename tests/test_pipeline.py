import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from run import demo, validate
from groundwater import model, explain, pca


class PipelineTests(unittest.TestCase):
    def test_feature_contract(self):
        self.assertEqual(model.FEATURES, ["Na", "K", "Mg", "Ca", "Cl", "HCO3"])
        self.assertEqual(model.FEATURES, pca.FEATURES)

    def test_balance(self):
        ions = pd.DataFrame(np.zeros((2, 6)), columns=model.FEATURES)
        ions.loc[0, "Na"] = 22.98977
        ions.loc[1, "Cl"] = 35.453
        np.testing.assert_allclose(model.charge_estimate(ions), [48.03, 0])

    def test_distance(self):
        distance, index = explain.nearest([[-33, 150], [-33.1, 150]], [[-33, 150]])
        np.testing.assert_allclose(distance, [0, 11.1195], atol=.001)
        self.assertEqual(index.tolist(), [0, 0])

    def test_cbe_boundary(self):
        with tempfile.TemporaryDirectory() as folder:
            path, _ = demo(Path(folder))
            data = pd.read_csv(path)
            data.loc[0, "pct_err"] = -5.0
            data.to_csv(path, index=False)
            validate(path)
            data.loc[0, "pct_err"] = 5.01
            data.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                validate(path)

    def test_demo_outputs(self):
        root = Path("outputs/demo")
        if not root.exists():
            self.skipTest("Run python run.py --demo first")
        audit = pd.read_csv(root / "model/out_of_sample_predictions.csv")
        self.assertEqual(set(audit.cv_fold), set(range(6)))
        for key in ["No", "spatial_block"]:
            self.assertEqual(audit.groupby(key).cv_fold.nunique().max(), 1)
        shap = pd.read_csv(root / "shap/observations_SHAP.csv")
        self.assertEqual(len(shap), 360)
        np.testing.assert_array_equal(shap.proximity.eq("near"), shap.distance_km.le(20))
        self.assertTrue(shap.distance_km.between(5, 20, inclusive="right").any())
        self.assertEqual(set(shap.proximity), {"near", "outside"})
        raw = shap.filter(regex="^SHAP_").sum(axis=1) + shap.baseline
        np.testing.assert_allclose(raw, shap.raw_prediction, atol=.02, rtol=1e-5)
        self.assertTrue((root / "shap/NSW_mine_proximity_SHAP.png").is_file())
