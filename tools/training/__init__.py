"""Training tools — train LightGBM classifier, compute metrics, persist model.

The agent selects the model type based on EDA. Here we expose the
interpretable LightGBM training routine with feature importance.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

import lightgbm as lgb

from config.settings import MODELS_DIR


class TrainingTools:
    """Model training tools (interpretable LightGBM + unsupervised fallback)."""

    @staticmethod
    def train_isolation_forest(
        df: pd.DataFrame,
        feature_names: List[str],
        model_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Unsupervised anomaly detection when no target column is available."""
        from sklearn.ensemble import IsolationForest

        X = df[feature_names].copy()
        for col in X.columns:
            if not pd.api.types.is_numeric_dtype(X[col].dtype):
                X[col] = LabelEncoder().fit_transform(X[col].astype(str))
        X = X.fillna(X.median(numeric_only=True))

        model = IsolationForest(
            n_estimators=200, contamination="auto", random_state=42,
        )
        model.fit(X)
        scores = -model.score_samples(X)  # higher = more anomalous
        predictions = (model.predict(X) == -1).astype(int)

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        model_name = model_name or "isolation_forest"
        model_path = MODELS_DIR / f"{model_name}.pkl"
        joblib.dump(model, model_path)

        return {
            "model_path": str(model_path),
            "model_type": "isolation_forest",
            "features": feature_names,
            "n_train": len(X),
            "n_test": 0,
            "accuracy": None,
            "f1_macro": None,
            "roc_auc": None,
            "classes": [0, 1],
            "feature_importance": {},
            "n_anomalies_detected": int(predictions.sum()),
            "score_threshold": float(np.percentile(scores, 95)),
        }

    @staticmethod
    def train_lightgbm(
        df: pd.DataFrame,
        target: str,
        feature_names: List[str],
        test_size: float = 0.2,
        model_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Train LightGBM and return metrics + model path."""
        X = df[feature_names].copy()
        y = df[target]

        for col in X.columns:
            if not pd.api.types.is_numeric_dtype(X[col].dtype):
                X[col] = LabelEncoder().fit_transform(X[col].astype(str))
        if not pd.api.types.is_numeric_dtype(y.dtype):
            y = LabelEncoder().fit_transform(y.astype(str))

        X = X.fillna(X.median(numeric_only=True))

        stratify = y if len(np.unique(y)) > 1 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=stratify
        )

        model = lgb.LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=7,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbosity=-1,
        )
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_proba = (
            model.predict_proba(X_test)[:, 1]
            if model.n_classes_ == 2
            else None
        )

        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        auc = roc_auc_score(y_test, y_proba) if y_proba is not None else None

        # Persist model
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        model_name = model_name or f"lgbm_{target}"
        model_path = MODELS_DIR / f"{model_name}.pkl"
        joblib.dump(model, model_path)

        return {
            "model_path": str(model_path),
            "model_type": "lightgbm",
            "features": feature_names,
            "n_train": len(X_train),
            "n_test": len(X_test),
            "accuracy": round(report.get("accuracy", 0), 4),
            "f1_macro": round(report.get("macro avg", {}).get("f1-score", 0), 4),
            "roc_auc": round(auc, 4) if auc is not None else None,
            "classes": [int(c) for c in np.unique(y)],
            "feature_importance": dict(
                zip(feature_names, model.feature_importances_.tolist())
            ),
        }
