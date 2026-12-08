"""FastAPI application for LogPulse.

Endpoints:
  POST   /ingest           - profile + ingest a dataset (agent picks loader)
  GET    /eda/{source}     - EDA report (cached by file hash)
  POST   /train            - train/select model (agent picks model from EDA)
  POST   /predict          - score anomalies + explain top features
  GET    /dashboard        - refresh-on-demand HTML dashboard
  GET    /datasets         - list available datasets
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from agents.graph import build_pipeline_graph, run_full_pipeline
from data_ingestion.loader import DataIngestion
from config.settings import DATASETS_DIR, SUPPORTED_DATASETS, MODELS_DIR, CACHE_DIR

app = FastAPI(title="LogPulse", version="0.1.0")

# Serve static dashboard assets
dashboard_static = Path(__file__).resolve().parent / "dashboard" / "static"
if dashboard_static.exists():
    app.mount("/static", StaticFiles(directory=str(dashboard_static)), name="static")


# ---------------------------------------------------------------------------
# Request/Response models
# ---------------------------------------------------------------------------
class IngestRequest(BaseModel):
    source: str
    file_path: str
    target_column: Optional[str] = None
    loader: Optional[str] = None  # agent decides if not provided


class TrainRequest(BaseModel):
    source: str
    file_path: str
    target_column: Optional[str] = None
    force_retrain: bool = False
    model_type: str = "auto"  # auto -> agent picks from EDA; or specific model name


class PredictRequest(BaseModel):
    source: str
    file_path: str
    target_column: Optional[str] = None
    row_index: Optional[int] = None


class PipelineResponse(BaseModel):
    dataset: Optional[str]
    source: str
    file_hash: Optional[str]
    loader_used: Optional[str]
    target_column: Optional[str]
    eda: Optional[Dict[str, Any]]
    feature_selection: Optional[Dict[str, Any]]
    training: Optional[Dict[str, Any]]
    inference: Optional[Dict[str, Any]]
    cache_hit: bool
    current_step: str
    error: Optional[str]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/")
def root():
    return {"service": "LogPulse", "status": "running", "datasets": SUPPORTED_DATASETS}


@app.get("/datasets")
def list_datasets():
    ingestion = DataIngestion()
    return {"available": ingestion.list_available(), "supported": SUPPORTED_DATASETS}


@app.post("/ingest", response_model=Dict[str, Any])
def ingest(req: IngestRequest):
    """Profile file, let agent pick loader, ingest, return row-free metadata."""
    if req.source not in SUPPORTED_DATASETS:
        raise HTTPException(status_code=400, detail=f"Unsupported source: {req.source}")

    ingestion = DataIngestion()
    try:
        profile = ingestion.profile_file(req.file_path)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    # Agent-driven loader choice (LLM picks; fallback to profiler suggestion)
    loader = req.loader or profile.suggested_loader

    info = ingestion.ingest(req.source, req.file_path, loader=loader,
                            target_column=req.target_column)

    return {
        "source": req.source,
        "file_path": req.file_path,
        "file_hash": info.file_hash,
        "loader_used": info.loader_used,
        "target_column": info.target_column,
        "shape": info.shape,
        "columns": info.columns,
        "dtypes": info.dtypes,
        "missing_counts": info.missing_counts,
        "row_count": info.row_count,
        "profile": {
            "extension": profile.extension,
            "size_bytes": profile.size_bytes,
            "first_line": profile.first_line,
            "sample_lines": profile.sample_lines,
            "suggested_loader": profile.suggested_loader,
        },
    }


@app.get("/eda/{source}")
def eda(source: str, file_path: str):
    """Run EDA on a dataset (row-free statistics only)."""
    if source not in SUPPORTED_DATASETS:
        raise HTTPException(status_code=400, detail=f"Unsupported source: {source}")

    try:
        result = run_full_pipeline(
            source=source,
            file_path=file_path,
            force_retrain=False,
            query_row_index=None,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(e))

    return {"eda": result.get("eda"), "dataset_info": result}


@app.post("/train", response_model=Dict[str, Any])
def train(req: TrainRequest):
    """Run full pipeline through training. Agent selects model from EDA."""
    if req.source not in SUPPORTED_DATASETS:
        raise HTTPException(status_code=400, detail=f"Unsupported source: {req.source}")

    try:
        result = run_full_pipeline(
            source=req.source,
            file_path=req.file_path,
            target_column=req.target_column,
            force_retrain=req.force_retrain,
            query_row_index=None,
            model_type=req.model_type,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(e))

    return result


@app.post("/predict", response_model=Dict[str, Any])
def predict(req: PredictRequest):
    """Score anomalies using cached model; explain top contributing features."""
    if req.source not in SUPPORTED_DATASETS:
        raise HTTPException(status_code=400, detail=f"Unsupported source: {req.source}")

    try:
        result = run_full_pipeline(
            source=req.source,
            file_path=req.file_path,
            target_column=req.target_column,
            force_retrain=False,
            query_row_index=req.row_index,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(e))

    return result


@app.get("/models")
def list_models():
    """Catalog of available model types."""
    from tools.training import SUPERVISED_MODELS, UNSUPERVISED_MODELS, INTERPRETABLE_SUPERVISED
    return {
        "supervised": SUPERVISED_MODELS,
        "unsupervised": UNSUPERVISED_MODELS,
        "interpretable_supervised": INTERPRETABLE_SUPERVISED,
        "all": SUPERVISED_MODELS + UNSUPERVISED_MODELS,
        "auto": "agent picks best model from EDA",
    }


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():
    """Refresh-on-demand dashboard (no WebSocket)."""
    html_path = Path(__file__).resolve().parent / "dashboard" / "templates" / "index.html"
    if not html_path.exists():
        return HTMLResponse(content="<h1>Dashboard not built yet</h1>", status_code=404)
    return HTMLResponse(content=html_path.read_text())


@app.get("/cache/status")
def cache_status():
    """Show what's cached (models + EDA) keyed by file hash."""
    models = []
    if MODELS_DIR.exists():
        for p in MODELS_DIR.glob("*.pkl"):
            models.append({"model": p.name, "size_bytes": p.stat().st_size})

    caches = []
    if CACHE_DIR.exists():
        for p in CACHE_DIR.glob("train_cache_*.json"):
            caches.append({"cache": p.name})

    return {"models_cached": models, "training_caches": caches}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
