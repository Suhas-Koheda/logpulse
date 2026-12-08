"""Inference Agent.

Retrieves the cached model and scores new queries for anomalies.
Returns score + top contributing features (explanation).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd

from tools.inference import InferenceTools


class InferenceAgent:
    """Agent that scores rows and explains anomalies."""

    def __init__(self) -> None:
        self.name = "inference_agent"

    def run(
        self,
        model_path: str,
        df: pd.DataFrame,
        feature_names: List[str],
        row_index: Optional[int] = None,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """Score the dataset and optionally explain a single row."""
        score_result = InferenceTools.score_anomaly(model_path, df, feature_names)

        explanation: Optional[Dict[str, Any]] = None
        if row_index is not None and 0 <= row_index < len(df):
            explanation = InferenceTools.explain_top_features(
                model_path, df, feature_names, row_index, top_k=top_k
            )

        return {
            "model_path": model_path,
            "n_rows": score_result["n_rows"],
            "n_anomalies": score_result["n_anomalies"],
            "anomaly_indices": score_result["anomaly_indices"],
            "anomaly_scores": score_result["anomaly_scores"],
            "threshold": score_result["threshold"],
            "explanation": explanation,
            "features_used": feature_names,
        }
