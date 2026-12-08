"""EDA Agent — analyzes column names, dtypes, and statistics only.

Never receives raw dataset rows. Receives DatasetInfo (columns, dtypes,
missing counts, cardinality, correlation hints) and produces an EDA report
that downstream agents consume.
"""

from __future__ import annotations

from typing import Any, Dict, List

from tools.eda import EDATools
from data_ingestion.loader import DatasetInfo


class EDAAgent:
    """Agent that performs exploratory data analysis on metadata only."""

    def __init__(self) -> None:
        self.name = "eda_agent"

    def run(
        self,
        df: "pd.DataFrame",
        dataset_info: DatasetInfo,
        max_cardinality: int = 50,
    ) -> Dict[str, Any]:
        """Run EDA on the DataFrame (server-side). Returns a row-free report.

        Args:
            df: The loaded DataFrame (never sent to the LLM).
            dataset_info: Metadata about the dataset.
            max_cardinality: Threshold for high-cardinality categorical flag.

        Returns:
            EDA report with recommendations for feature selection.
        """
        import pandas as pd  # noqa: F401  (type hint only)

        # Compute row-free statistics via EDA tools
        column_profile = EDATools.column_profile(df)
        missing = EDATools.missing_summary(df)
        card = EDATools.cardinality_report(df, max_cardinality=max_cardinality)

        numeric = df.select_dtypes(include=["number"])
        corr = EDATools.correlation_matrix(numeric) if len(numeric.columns) >= 2 else {}

        columns = dataset_info.columns
        dtypes = dataset_info.dtypes
        missing_counts = dataset_info.missing_counts
        n_rows = dataset_info.row_count

        # Identify numeric vs categorical
        numeric_cols: List[str] = []
        categorical_cols: List[str] = []
        for col, dtype in dtypes.items():
            if "int" in dtype or "float" in dtype:
                numeric_cols.append(col)
            else:
                categorical_cols.append(col)

        # High missing columns (>50%)
        high_missing = [
            col for col, cnt in missing_counts.items()
            if cnt / n_rows > 0.5
        ]

        # High cardinality
        high_card = [
            col for col, info in card.items()
            if info.get("high_cardinality")
        ]

        eda_report: Dict[str, Any] = {
            "dataset": dataset_info.name,
            "source": dataset_info.source,
            "shape": dataset_info.shape,
            "n_rows": n_rows,
            "columns": columns,
            "numeric_columns": numeric_cols,
            "categorical_columns": categorical_cols,
            "high_missing_columns": high_missing,
            "high_cardinality_columns": high_card,
            "missing_summary": missing,
            "column_profile": column_profile,
            "correlation_hints": corr,
            "recommended_drop": list(set(high_missing + high_card)),
            "eda_complete": True,
        }

        return eda_report
