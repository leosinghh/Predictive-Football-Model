"""Verify the deployed environment can train, calibrate and reload an ML model."""
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import train
import build_snapshot


class MLRuntimeTest(unittest.TestCase):
    def test_classifier_calibrator_and_serialization(self):
        rng = np.random.default_rng(42)
        X = pd.DataFrame(rng.normal(size=(90, 4)), columns=list("abcd"))
        y = np.tile([0, 1, 2], 30)
        with threadpool_limits(limits=1):
            model = HistGradientBoostingClassifier(max_iter=5, random_state=42)
            model.fit(X.iloc[:60], y[:60])
            calibration_X = np.log(np.clip(model.predict_proba(X.iloc[60:]), 1e-9, 1))
            calibrator = LogisticRegression().fit(calibration_X, y[60:])
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "model.joblib"
                joblib.dump({"model": model, "calibrator": calibrator}, path)
                restored = joblib.load(path)
                raw = restored["model"].predict_proba(X.iloc[:3])
                result = restored["calibrator"].predict_proba(np.log(np.clip(raw, 1e-9, 1)))
        self.assertEqual(result.shape, (3, 3))
        self.assertTrue(np.isfinite(result).all())
        np.testing.assert_allclose(result.sum(axis=1), 1.0)


if __name__ == "__main__":
    unittest.main()
