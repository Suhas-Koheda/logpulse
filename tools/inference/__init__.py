"""Inference tools — score anomalies with cached model, explain top
contributing features. Supports interpretable LightGBM, XGBoost, forests,
boosting, logistic regression, decision trees, Naive Bayes, KNN (supervised);
Isolation Forest, One-Class SVM, Local Outlier Factor, Elliptic Envelope,
PCA reconstruction, KMeans distance, Gaussian Mixture, PyTorch Autoencoder
(unsupervised).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from tools.training import _raw_anomaly_score, UNSUPERVISED_MODEL_TYPES


class InferenceTools:
    """Anomaly scoring and explanation tools."""

    @staticmethod
    def _prepare_X(df: pd.DataFrame, feature_names: List[str]) -> pd.DataFrame:
        X = df[feature_names].copy()
        for col in X.columns:
            if not pd.api.types.is_numeric_dtype(X[col].dtype):
                X[col] = LabelEncoder().fit_transform(X[col].astype(str))
        X = X.fillna(X.median(numeric_only=True))
        return X

    @staticmethod
    def _anomaly_proba(model: Any, X: pd.DataFrame) -> np.ndarray:
        """Return per-row anomaly probability in [0, 1]."""
        name = type(model).__name__
        X_np = X.to_numpy(dtype=float) if hasattr(X, "to_numpy") else np.asarray(X, dtype=float)

        if name in UNSUPERVISED_MODEL_TYPES:
            raw = _raw_anomaly_score(model, X_np if name != "IsolationForest" else X)
            lo, hi = float(np.min(raw)), float(np.max(raw))
            proba = (raw - lo) / (hi - lo + 1e-12)
            return proba

        if hasattr(model, "predict_proba"):
            n_classes = getattr(model, "n_classes_", 2)
            proba_arr = model.predict_proba(X)
            if n_classes == 2:
                return proba_arr[:, 1]
            return proba_arr.max(axis=1)

        return model.predict(X).astype(float)

    @staticmethod
    def score_anomaly(
        model_path: str | Path,
        df: pd.DataFrame,
        feature_names: List[str],
    ) -> Dict[str, Any]:
        model = joblib.load(model_path)
        X = InferenceTools._prepare_X(df, feature_names)

        proba = InferenceTools._anomaly_proba(model, X)
        predictions = (proba >= 0.5).astype(int)
        anomaly_indices = np.where(predictions == 1)[0].tolist()

        return {
            "n_rows": len(df),
            "n_anomalies": int(len(anomaly_indices)),
            "anomaly_indices": anomaly_indices[:100],
            "anomaly_scores": proba.tolist(),
            "threshold": 0.5,
        }

    @staticmethod
    def explain_top_features(
        model_path: str | Path,
        df: pd.DataFrame,
        feature_names: List[str],
        row_index: int,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        model = joblib.load(model_path)
        X = InferenceTools._prepare_X(df, feature_names)

        row = X.iloc[[row_index]]
        proba = float(InferenceTools._anomaly_proba(model, row)[0])

        if hasattr(model, "feature_importances_"):
            importance = model.feature_importances_
            total = importance.sum() if importance.sum() > 0 else 1
            weights = importance / total
        elif hasattr(model, "coef_"):
            coef = np.abs(model.coef_)
            vals = coef.sum(axis=0) if coef.ndim == 2 else coef
            total = vals.sum() if vals.sum() > 0 else 1
            weights = vals / total
        else:
            weights = np.ones(len(feature_names)) / max(len(feature_names), 1)

        contributions = sorted(
            [
                {"feature": f, "importance": round(float(w), 4)}
                for f, w in zip(feature_names, weights)
            ],
            key=lambda x: x["importance"],
            reverse=True,
        )[:top_k]

        return {
            "row_index": row_index,
            "anomaly_probability": round(proba, 4),
            "top_contributing_features": contributions,
        }
