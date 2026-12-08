"""EDA tools — statistical profiling, correlations, missing values, cardinality.

All tools operate on pandas DataFrames server-side and return compact,
row-free summaries for the LangGraph agent / LLM to reason over.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


class EDATools:
    """Exploratory data analysis tools (metadata only)."""

    # ------------------------------------------------------------------
    # Column profile
    # ------------------------------------------------------------------
    @staticmethod
    def column_profile(df: pd.DataFrame) -> Dict[str, Any]:
        profile: Dict[str, Any] = {}
        for col in df.columns:
            series = df[col]
            entry: Dict[str, Any] = {
                "dtype": str(series.dtype),
                "missing": int(series.isna().sum()),
                "missing_pct": round(float(series.isna().mean() * 100), 2),
                "n_unique": int(series.nunique(dropna=True)),
            }
            if pd.api.types.is_numeric_dtype(series.dtype):
                entry.update(
                    {
                        "mean": round(float(series.mean()), 4),
                        "std": round(float(series.std()), 4),
                        "min": float(series.min()),
                        "max": float(series.max()),
                        "median": float(series.median()),
                    }
                )
            else:
                try:
                    mode = series.mode()
                    entry["top"] = str(mode.iloc[0]) if not mode.empty else None
                    entry["top_freq"] = int(series.value_counts().iloc[0]) if len(series.value_counts()) else 0
                except Exception:
                    entry["top"] = None
                    entry["top_freq"] = 0
            profile[col] = entry
        return profile

    # ------------------------------------------------------------------
    # Correlation
    # ------------------------------------------------------------------
    @staticmethod
    def correlation_matrix(df: pd.DataFrame, target: Optional[str] = None) -> Dict[str, Any]:
        numeric = df.select_dtypes(include=[np.number])
        if len(numeric.columns) < 2:
            return {"columns": [], "matrix": []}
        corr = numeric.corr().round(3)
        result: Dict[str, Any] = {
            "columns": list(corr.columns),
            "matrix": corr.values.tolist(),
        }
        if target and target in numeric.columns:
            result["target_corr"] = numeric.corrwith(numeric[target]).round(3).to_dict()
        return result

    # ------------------------------------------------------------------
    # Missing values
    # ------------------------------------------------------------------
    @staticmethod
    def missing_summary(df: pd.DataFrame) -> Dict[str, Any]:
        missing = df.isna().sum()
        missing = missing[missing > 0].sort_values(ascending=False)
        return {
            col: {"count": int(cnt), "pct": round(float(cnt / len(df) * 100), 2)}
            for col, cnt in missing.items()
        }

    # ------------------------------------------------------------------
    # Cardinality
    # ------------------------------------------------------------------
    @staticmethod
    def cardinality_report(df: pd.DataFrame, max_cardinality: int = 50) -> Dict[str, Any]:
        report: Dict[str, Any] = {}
        for col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col].dtype):
                nunique = int(df[col].nunique(dropna=True))
                report[col] = {
                    "n_unique": nunique,
                    "high_cardinality": nunique > max_cardinality,
                }
        return report
