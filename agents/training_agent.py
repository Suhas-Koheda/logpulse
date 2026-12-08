"""Training Agent.

Trains a model on the selected features. Agent picks model type from EDA /
mode:
- supervised (target present)  → interpretable LightGBM classifier
- unsupervised (no target)     → Isolation Forest anomaly detector

Result is cached to disk keyed by dataset file hash so retraining is
skipped when the dataset hasn't changed.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from tools.training import TrainingTools
from config.settings import MODELS_DIR, CACHE_DIR


class TrainingAgent:
    """Agent that trains and caches the ML model."""

    def __init__(self) -> None:
        self.name = "training_agent"
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)

    def run(
        self,
        df: pd.DataFrame,
        selection_report: Dict[str, Any],
        dataset_info: "DatasetInfo",
        force_retrain: bool = False,
        model_type: str = "auto",
        eda_report: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Train if not already cached. Cache key = file hash + features + target + model."""
        target = selection_report.get("target_column")
        features = selection_report["selected_features"]
        source = dataset_info.source
        file_hash = dataset_info.file_hash
        mode = selection_report.get("mode", "supervised")

        fingerprint = hashlib.sha256(
            f"{source}:{file_hash}:{target}:{','.join(sorted(features))}".encode()
        ).hexdigest()[:16]

        cache_path = CACHE_DIR / f"train_cache_{fingerprint}.json"
        model_path = MODELS_DIR / f"model_{fingerprint}.pkl"

        if not force_retrain and cache_path.exists() and model_path.exists():
            cached = json.loads(cache_path.read_text())
            cached["cache_hit"] = True
            cached["model_path"] = str(model_path)
            return cached

        # Dispatch model type — agent picks model_type="auto" to select from EDA
        if mode == "unsupervised" or not target:
            report = TrainingTools.train_unsupervised(
                df, feature_names=features, model_type=model_type,
                eda_report=eda_report, model_name=f"m_{fingerprint}",
            )
        else:
            report = TrainingTools.train_model(
                df, target=target, feature_names=features, model_type=model_type,
                eda_report=eda_report, model_name=f"m_{fingerprint}",
            )

        # But TrainingTools saved model under a default name; rename to fingerprint
        default_saved = report.get("model_path")
        if default_saved and Path(default_saved).exists():
            import shutil
            shutil.copy(default_saved, model_path)

        cache_entry = {
            **report,
            "model_path": str(model_path),   # canonical fingerprinted model file
            "cache_hit": False,
            "fingerprint": fingerprint,
            "dataset": dataset_info.name,
            "source": source,
            "target": target,
            "features": features,
            "mode": mode,
            "trained_at": datetime.now(timezone.utc).isoformat(),
        }
        cache_path.write_text(json.dumps(cache_entry, indent=2))

        report["cache_hit"] = False
        report["model_path"] = str(model_path)
        report["fingerprint"] = fingerprint
        return report

    def get_cached_model_path(self, fingerprint: str) -> Optional[str]:
        p = MODELS_DIR / f"model_{fingerprint}.pkl"
        return str(p) if p.exists() else None
