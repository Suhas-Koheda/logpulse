"""Training tools — classified model catalog.

Supervised (labels present):
  lightgbm, xgboost, random_forest, extra_trees, gradient_boosting,
  hist_gradient_boosting, logistic_regression, decision_tree,
  gaussian_nb, knn

Unsupervised (no labels — anomaly detection):
  isolation_forest, one_class_svm, local_outlier_factor,
  elliptic_envelope, pca_reconstruction, kmeans_distance,
  gaussian_mixture, torch_autoencoder

Model type can be "auto" → the agent picks based on EDA / data shape.
All models are interpretable-leaning; LightGBM preferred when available.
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

from config.settings import MODELS_DIR


# ===========================================================================
# Supervised catalog
# ===========================================================================
def _supervised_registry():
    import lightgbm as lgb
    from xgboost import XGBClassifier
    from sklearn.ensemble import (
        RandomForestClassifier, ExtraTreesClassifier,
        GradientBoostingClassifier, HistGradientBoostingClassifier,
    )
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier

    return {
        "lightgbm": lgb.LGBMClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=7,
            subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1,
        ),
        "xgboost": XGBClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=7,
            subsample=0.8, colsample_bytree=0.8, random_state=42,
            eval_metric="logloss", verbosity=0,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200, max_depth=None, random_state=42, n_jobs=-1,
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=200, random_state=42, n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_depth=7, random_state=42,
        ),
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=42),
        "decision_tree": DecisionTreeClassifier(max_depth=8, random_state=42),
        "gaussian_nb": GaussianNB(),
        "knn": KNeighborsClassifier(n_neighbors=5),
    }


SUPERVISED_MODELS = [
    "lightgbm", "xgboost", "random_forest", "extra_trees",
    "gradient_boosting", "hist_gradient_boosting", "logistic_regression",
    "decision_tree", "gaussian_nb", "knn",
]

INTERPRETABLE_SUPERVISED = [
    "lightgbm", "xgboost", "random_forest", "extra_trees", "gradient_boosting",
    "hist_gradient_boosting", "logistic_regression", "decision_tree", "gaussian_nb",
]

UNSUPERVISED_MODELS = [
    "isolation_forest", "one_class_svm", "local_outlier_factor",
    "elliptic_envelope", "pca_reconstruction", "kmeans_distance",
    "gaussian_mixture", "torch_autoencoder",
]

ALL_MODELS = SUPERVISED_MODELS + UNSUPERVISED_MODELS


# ===========================================================================
# Unsupervised wrappers
# ===========================================================================
class KMeansDistanceDetector:
    """Anomaly score = distance to nearest cluster centroid."""

    def __init__(self, n_clusters: int = 5):
        self.n_clusters = n_clusters
        self.kmeans = None

    def fit(self, X):
        from sklearn.cluster import KMeans
        n_clusters = max(1, min(self.n_clusters, len(X) - 1))
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        self.kmeans.fit(X)
        return self

    def score_samples(self, X):  # higher = more anomalous
        return self.kmeans.transform(X).min(axis=1)

    def predict(self, X):
        s = self.score_samples(X)
        thr = np.percentile(s, 95)
        return np.where(s > thr, -1, 1)


class PCAReconstructionDetector:
    """Anomaly score = reconstruction error on top-k principal components."""

    def __init__(self, variance_ratio: float = 0.9):
        self.variance_ratio = variance_ratio
        self.pca = None

    def fit(self, X):
        from sklearn.decomposition import PCA
        n_components = max(1, min(X.shape[1], X.shape[0]) - 1)
        self.pca = PCA(n_components=min(n_components, X.shape[1]), random_state=42)
        self.pca.fit(X)
        return self

    def score_samples(self, X):  # higher = more anomalous
        X_rec = self.pca.inverse_transform(self.pca.transform(X))
        return ((X - X_rec) ** 2).mean(axis=1)

    def predict(self, X):
        s = self.score_samples(X)
        thr = np.percentile(s, 95)
        return np.where(s > thr, -1, 1)


# Module-level torch module (must not be defined inside a function so joblib/pickle can find it)
try:
    import torch
    import torch.nn as nn

    class _AutoencoderModule(nn.Module):
        def __init__(self, input_dim: int, hidden: int, latent: int):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(input_dim, hidden), nn.ReLU(),
                nn.Linear(hidden, latent), nn.ReLU(),
            )
            self.decoder = nn.Sequential(
                nn.Linear(latent, hidden), nn.ReLU(),
                nn.Linear(hidden, input_dim),
            )

        def forward(self, x):
            return self.decoder(self.encoder(x))

except Exception:  # torch unavailable
    class _AutoencoderModule:  # type: ignore[no-redef]
        pass


class TorchAutoencoderDetector:
    """PyTorch autoencoder reconstruction-error anomaly detector."""

    def __init__(self, latent_dim: int = 4, epochs: int = 50, lr: float = 1e-3):
        self.latent_dim = latent_dim
        self.epochs = epochs
        self.lr = lr
        self.model = None
        self.threshold = None

    def _build(self, input_dim: int):
        hidden = max(8, input_dim * 2)
        return _AutoencoderModule(input_dim, hidden, self.latent_dim)

    def fit(self, X):
        import torch

        X_t = torch.tensor(X, dtype=torch.float32)
        input_dim = X.shape[1]
        self.model = self._build(input_dim)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        loss_fn = torch.nn.MSELoss()

        self.model.train()
        for _ in range(self.epochs):
            opt.zero_grad()
            out = self.model(X_t)
            loss = loss_fn(out, X_t)
            loss.backward()
            opt.step()

        self.model.eval()
        with torch.no_grad():
            recon = self.model(X_t)
            err = ((recon - X_t) ** 2).mean(dim=1).numpy()
        self.threshold = float(np.percentile(err, 95))
        return self

    def score_samples(self, X):  # higher = more anomalous
        import torch

        X_t = torch.tensor(X, dtype=torch.float32)
        self.model.eval()
        with torch.no_grad():
            recon = self.model(X_t)
            err = ((recon - X_t) ** 2).mean(dim=1).numpy()
        return err

    def predict(self, X):
        s = self.score_samples(X)
        thr = self.threshold if self.threshold is not None else np.percentile(s, 95)
        return np.where(s > thr, -1, 1)


# ===========================================================================
# Feature prep
# ===========================================================================
def _prep_X(df: pd.DataFrame, feature_names: List[str]) -> pd.DataFrame:
    X = df[feature_names].copy()
    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col].dtype):
            X[col] = LabelEncoder().fit_transform(X[col].astype(str))
    X = X.fillna(X.median(numeric_only=True))
    return X


# ===========================================================================
# Model selection (agent picks from EDA)
# ===========================================================================
def choose_model_type(
    eda_report: Optional[Dict[str, Any]] = None,
    n_rows: int = 0,
    n_features: int = 0,
    mode: str = "supervised",
    n_classes: int = 2,
    class_imbalance: float = 0.5,
) -> str:
    """Heuristic model selection based on EDA / data shape.

    An LLM agent may override this; this is the deterministic fallback.
    """
    eda_report = eda_report or {}
    numeric = len(eda_report.get("numeric_columns", []))
    categorical = len(eda_report.get("categorical_columns", []))
    total = numeric + categorical or n_features

    if mode == "unsupervised":
        if n_features > 30:
            return "pca_reconstruction"
        if n_rows > 500:
            return "isolation_forest"
        if n_features > 10:
            return "torch_autoencoder"
        return "isolation_forest"

    # supervised
    if n_rows < 200:
        return "decision_tree" if n_features <= 8 else "logistic_regression"
    if class_imbalance < 0.1:
        return "lightgbm"
    if numeric == total and n_features > 5:
        return "lightgbm"
    if categorical > numeric:
        return "random_forest"
    return "lightgbm"


# ===========================================================================
# Supervised training
# ===========================================================================
def train_model(
    df: pd.DataFrame,
    target: str,
    feature_names: List[str],
    model_type: str = "auto",
    test_size: float = 0.2,
    model_name: Optional[str] = None,
    eda_report: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Train any supervised classifier; returns metrics + model path."""
    X = _prep_X(df, feature_names)
    y_raw = df[target]

    if pd.api.types.is_numeric_dtype(y_raw.dtype):
        y = y_raw.astype(int).to_numpy()
        le = None
    else:
        le = LabelEncoder()
        y = le.fit_transform(y_raw.astype(str))

    classes = np.unique(y)
    n_classes = len(classes)

    # class imbalance
    if n_classes > 1:
        counts = np.bincount(y.astype(int))
        class_imbalance = counts.min() / counts.sum()
    else:
        class_imbalance = 1.0

    if model_type in (None, "auto"):
        model_type = choose_model_type(
            eda_report=eda_report, n_rows=len(X), n_features=X.shape[1],
            mode="supervised", n_classes=n_classes, class_imbalance=class_imbalance,
        )
    if model_type not in SUPERVISED_MODELS:
        raise ValueError(f"Unknown supervised model_type: {model_type}. Choose from {SUPERVISED_MODELS}")

    stratify = y if n_classes > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=stratify,
    )

    model = _supervised_registry()[model_type]
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = None
    if n_classes == 2 and hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]

    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    auc = roc_auc_score(y_test, y_proba) if y_proba is not None else None

    # Feature importance
    feature_importance: Dict[str, float] = {}
    if hasattr(model, "feature_importances_"):
        vals = model.feature_importances_
        feature_importance = {f: float(v) for f, v in zip(feature_names, vals)}
    elif hasattr(model, "coef_"):
        coef = np.abs(model.coef_)
        vals = coef.sum(axis=0) if coef.ndim == 2 else coef
        feature_importance = {f: float(v) for f, v in zip(feature_names, vals)}

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_name = model_name or f"{model_type}_{target}"
    model_path = MODELS_DIR / f"{model_name}.pkl"
    joblib.dump(model, model_path)

    return {
        "model_path": str(model_path),
        "model_type": model_type,
        "features": feature_names,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "accuracy": round(report.get("accuracy", 0), 4),
        "f1_macro": round(report.get("macro avg", {}).get("f1-score", 0), 4),
        "roc_auc": round(auc, 4) if auc is not None else None,
        "classes": [int(c) for c in classes],
        "feature_importance": feature_importance,
    }


# Backward-compatible LightGBM wrapper
def train_lightgbm(
    df: pd.DataFrame,
    target: str,
    feature_names: List[str],
    test_size: float = 0.2,
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    return train_model(df, target, feature_names, model_type="lightgbm",
                       test_size=test_size, model_name=model_name)


# ===========================================================================
# Unsupervised training
# ===========================================================================
def train_unsupervised(
    df: pd.DataFrame,
    feature_names: List[str],
    model_type: str = "auto",
    model_name: Optional[str] = None,
    eda_report: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    X = _prep_X(df, feature_names).to_numpy(dtype=float)

    if model_type in (None, "auto"):
        model_type = choose_model_type(
            eda_report=eda_report, n_rows=X.shape[0], n_features=X.shape[1],
            mode="unsupervised",
        )
    if model_type not in UNSUPERVISED_MODELS:
        raise ValueError(f"Unknown unsupervised model_type: {model_type}. Choose from {UNSUPERVISED_MODELS}")

    if model_type == "isolation_forest":
        from sklearn.ensemble import IsolationForest
        model = IsolationForest(n_estimators=200, contamination="auto", random_state=42)
    elif model_type == "one_class_svm":
        from sklearn.svm import OneClassSVM
        model = OneClassSVM(kernel="rbf", nu=0.05)
    elif model_type == "local_outlier_factor":
        from sklearn.neighbors import LocalOutlierFactor
        model = LocalOutlierFactor(n_neighbors=20, novelty=True, contamination="auto")
    elif model_type == "elliptic_envelope":
        from sklearn.covariance import EllipticEnvelope
        model = EllipticEnvelope(contamination=0.05, random_state=42)
    elif model_type == "pca_reconstruction":
        model = PCAReconstructionDetector()
    elif model_type == "kmeans_distance":
        model = KMeansDistanceDetector()
    elif model_type == "gaussian_mixture":
        from sklearn.mixture import GaussianMixture
        n_components = max(1, min(5, len(X) - 1))
        model = GaussianMixture(n_components=n_components, random_state=42)
    elif model_type == "torch_autoencoder":
        model = TorchAutoencoderDetector(latent_dim=max(2, X.shape[1] // 2))
    else:
        raise ValueError(model_type)

    model.fit(X)

    try:
        raw = _raw_anomaly_score(model, X)
        predictions = (model.predict(X) == -1).astype(int)
    except Exception:
        raw = _raw_anomaly_score(model, X)
        predictions = (raw > np.percentile(raw, 95)).astype(int)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_name = model_name or model_type
    model_path = MODELS_DIR / f"{model_name}.pkl"
    joblib.dump(model, model_path)

    return {
        "model_path": str(model_path),
        "model_type": model_type,
        "features": feature_names,
        "n_train": len(X),
        "n_test": 0,
        "accuracy": None,
        "f1_macro": None,
        "roc_auc": None,
        "classes": [0, 1],
        "feature_importance": {},
        "n_anomalies_detected": int(predictions.sum()),
        "score_threshold": float(np.percentile(raw, 95)),
    }


def train_isolation_forest(
    df: pd.DataFrame,
    feature_names: List[str],
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    return train_unsupervised(df, feature_names, model_type="isolation_forest",
                              model_name=model_name)


class TrainingTools:
    """Classified training toolbox (thin wrapper over module functions)."""

    train_model = staticmethod(train_model)
    train_lightgbm = staticmethod(train_lightgbm)
    train_unsupervised = staticmethod(train_unsupervised)
    train_isolation_forest = staticmethod(train_isolation_forest)
    choose_model_type = staticmethod(choose_model_type)

    SUPERVISED_MODELS = SUPERVISED_MODELS
    UNSUPERVISED_MODELS = UNSUPERVISED_MODELS
    ALL_MODELS = ALL_MODELS
    INTERPRETABLE_SUPERVISED = INTERPRETABLE_SUPERVISED


# ===========================================================================
# Scoring dispatch (shared with inference tools)
# ===========================================================================
UNSUPERVISED_MODEL_TYPES = {
    "IsolationForest", "OneClassSVM", "LocalOutlierFactor",
    "EllipticEnvelope", "GaussianMixture",
    "KMeansDistanceDetector", "PCAReconstructionDetector",
    "TorchAutoencoderDetector",
}


def _raw_anomaly_score(model: Any, X) -> np.ndarray:
    """Raw anomaly score; higher = more anomalous."""
    name = type(model).__name__

    if name == "IsolationForest":
        return -model.score_samples(X)
    if name == "OneClassSVM":
        return -model.score_samples(X)
    if name == "LocalOutlierFactor":
        return -model.score_samples(X)
    if name == "EllipticEnvelope":
        return -model.score_samples(X)
    if name == "GaussianMixture":
        return -model.score_samples(X)
    if name in ("KMeansDistanceDetector", "PCAReconstructionDetector", "TorchAutoencoderDetector"):
        return model.score_samples(X)
    return np.asarray(model.predict(X)).astype(float)
