"""Feature selection tools — univariate selection, LightGBM importance,
correlation pruning. Returns rankings, never raw rows.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, chi2, f_classif, mutual_info_classif
from sklearn.preprocessing import LabelEncoder

import lightgbm as lgb


class FeatureSelectionTools:
    """Feature selection tools used by the feature-selection agent."""

    # ------------------------------------------------------------------
    # Univariate selection (SelectKBest)
    # ------------------------------------------------------------------
    @staticmethod
    def select_univariate(
        df: pd.DataFrame,
        target: str,
        k: int = 10,
        score_func: str = "f_classif",
    ) -> Dict[str, Any]:
        numeric = df.select_dtypes(include=[np.number]).drop(columns=[target], errors="ignore")
        y = df[target]

        if not pd.api.types.is_numeric_dtype(y.dtype):
            y = LabelEncoder().fit_transform(y.astype(str))

        func_map = {
            "f_classif": f_classif,
            "mutual_info": mutual_info_classif,
            "chi2": chi2,
        }
        func = func_map.get(score_func, f_classif)

        X = numeric.fillna(numeric.median(numeric_only=True))
        selector = SelectKBest(score_func=func, k=min(k, X.shape[1]))
        selector.fit(X, y)

        scores = (
            pd.DataFrame({"feature": X.columns, "score": selector.scores_})
            .sort_values("score", ascending=False)
        )

        selected = list(selector.get_feature_names_out())
        return {
            "selected_features": selected,
            "scores": scores.to_dict("records"),
            "method": f"SelectKBest({score_func})",
            "k": k,
        }

    # ------------------------------------------------------------------
    # LightGBM gain-based importance
    # ------------------------------------------------------------------
    @staticmethod
    def select_importance(
        df: pd.DataFrame,
        target: str,
        feature_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        feature_names = feature_names or [c for c in df.columns if c != target]
        X = df[feature_names].copy()
        y = df[target]

        for col in X.columns:
            if not pd.api.types.is_numeric_dtype(X[col].dtype):
                X[col] = LabelEncoder().fit_transform(X[col].astype(str))
        if not pd.api.types.is_numeric_dtype(y.dtype):
            y = LabelEncoder().fit_transform(y.astype(str))

        X = X.fillna(X.median(numeric_only=True))

        model = lgb.LGBMClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            random_state=42,
            verbosity=-1,
        )
        model.fit(X, y)

        importance = (
            pd.DataFrame(
                {"feature": feature_names, "importance": model.feature_importances_}
            )
            .sort_values("importance", ascending=False)
        )

        return {
            "ranking": importance.to_dict("records"),
            "top_features": importance.head(10)["feature"].tolist(),
            "method": "lightgbm_gain",
        }

    # ------------------------------------------------------------------
    # Remove highly correlated pairs
    # ------------------------------------------------------------------
    @staticmethod
    def remove_highly_correlated(
        df: pd.DataFrame,
        threshold: float = 0.9,
        target: Optional[str] = None,
    ) -> Dict[str, Any]:
        numeric = df.select_dtypes(include=[np.number])
        if target and target in numeric.columns:
            numeric = numeric.drop(columns=[target])

        corr = numeric.corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        to_drop = [col for col in upper.columns if any(upper[col] > threshold)]

        return {
            "dropped_features": to_drop,
            "remaining_features": [c for c in numeric.columns if c not in to_drop],
            "threshold": threshold,
        }
