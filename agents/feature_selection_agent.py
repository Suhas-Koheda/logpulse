"""Feature Selection Agent.

Picks features based on EDA report + optional per-source config override.
Never sees raw rows — works on column names, correlation hints, and
importance scores returned by tools.

Two modes:
- supervised:   target column present → correlation + univariate + LightGBM importance
- unsupervised: no target            → drop noise/IDs, keep informative columns
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd

from tools.feature_selection import FeatureSelectionTools
from data_ingestion.loader import DatasetInfo


class FeatureSelectionAgent:
    """Agent that selects features for model training."""

    def __init__(self, config_override: Optional[Dict[str, Any]] = None):
        """config_override: {source_name: {"include": [...], "exclude": [...]}}"""
        self.name = "feature_selection_agent"
        self.config_override = config_override or {}

    def run(
        self,
        eda_report: Dict[str, Any],
        dataset_info: DatasetInfo,
        target_column: Optional[str],
        df: pd.DataFrame,
        k: int = 10,
    ) -> Dict[str, Any]:
        source = dataset_info.source

        # Is there a real target column in the dataframe?
        has_target = bool(target_column) and target_column in df.columns

        if has_target:
            return self._supervised(eda_report, dataset_info, target_column, df, k, source)
        return self._unsupervised(eda_report, dataset_info, df, k, source)

    # ------------------------------------------------------------------
    # Supervised
    # ------------------------------------------------------------------
    def _supervised(
        self,
        eda_report: Dict[str, Any],
        dataset_info: DatasetInfo,
        target_column: str,
        df: pd.DataFrame,
        k: int,
        source: str,
    ) -> Dict[str, Any]:
        all_features = [c for c in dataset_info.columns if c != target_column]

        eda_drops = set(eda_report.get("recommended_drop", []))
        eda_drops.discard(target_column)
        candidates = [c for c in all_features if c not in eda_drops]

        if len(candidates) >= 2:
            corr_result = FeatureSelectionTools.remove_highly_correlated(
                df[candidates + [target_column]], threshold=0.9, target=target_column,
            )
            corr_drops = set(corr_result.get("dropped_features", []))
            candidates = [c for c in candidates if c not in corr_drops]

        candidates = self._apply_override(candidates, source)

        if len(candidates) > k:
            uni_result = FeatureSelectionTools.select_univariate(
                df, target=target_column, k=k, score_func="f_classif",
            )
            selected = uni_result.get("selected_features", candidates[:k])
            selected = [c for c in selected if c in candidates]
            if not selected:
                selected = candidates[:k]
        else:
            selected = candidates
            uni_result = {"selected_features": selected, "scores": [], "method": "passthrough", "k": len(selected)}

        ranking: List[Dict[str, Any]] = []
        if selected:
            imp_result = FeatureSelectionTools.select_importance(
                df, target=target_column, feature_names=selected,
            )
            ranking = imp_result.get("ranking", [])

        return {
            "dataset": dataset_info.name,
            "source": source,
            "mode": "supervised",
            "target_column": target_column,
            "initial_features": len(all_features),
            "selected_features": selected,
            "n_selected": len(selected),
            "univariate": uni_result,
            "importance_ranking": ranking[:10],
            "config_applied": bool(self.config_override.get(source)),
            "selection_complete": True,
        }

    # ------------------------------------------------------------------
    # Unsupervised
    # ------------------------------------------------------------------
    def _unsupervised(
        self,
        eda_report: Dict[str, Any],
        dataset_info: DatasetInfo,
        df: pd.DataFrame,
        k: int,
        source: str,
    ) -> Dict[str, Any]:
        all_features = list(dataset_info.columns)

        eda_drops = set(eda_report.get("recommended_drop", []))
        candidates = [c for c in all_features if c not in eda_drops]

        candidates = self._apply_override(candidates, source)

        selected = candidates[:k] if len(candidates) > k else candidates

        return {
            "dataset": dataset_info.name,
            "source": source,
            "mode": "unsupervised",
            "target_column": None,
            "initial_features": len(all_features),
            "selected_features": selected,
            "n_selected": len(selected),
            "univariate": {"method": "unsupervised_filter"},
            "importance_ranking": [],
            "config_applied": bool(self.config_override.get(source)),
            "selection_complete": True,
        }

    # ------------------------------------------------------------------
    # Override
    # ------------------------------------------------------------------
    def _apply_override(self, candidates: List[str], source: str) -> List[str]:
        override = self.config_override.get(source, {})
        include = override.get("include")
        exclude = override.get("exclude", [])
        if include:
            candidates = [c for c in include if c in candidates]
        if exclude:
            candidates = [c for c in candidates if c not in exclude]
        return candidates
