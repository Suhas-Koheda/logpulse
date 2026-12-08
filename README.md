# LogPulse

![LogPulse Architecture](logpulse_architecture_simple.png)


**FastAPI + LangGraph multi-agent pipeline for log anomaly detection.**

LogPulse ingests log datasets (HDFS v1, BGL, OpenStack, or any custom
format), runs agent-driven exploratory data analysis, selects features,
trains an interpretable ML model, caches it keyed by dataset content
hash, and answers queries with **anomaly score + top contributing
features**. A refresh-on-demand dashboard is served at `/dashboard`.

---

## Requirements

- Python 3.12+
- Disk space: check with `df -h /`
- GitHub CLI (`gh`) for repo push

## Quickstart

```bash
cd projects/logpulse
python3 -m venv .venv
source .venv/bin/activate

pip install fastapi uvicorn pandas numpy scikit-learn lightgbm joblib \
    langgraph requests pyarrow python-multipart jinja2
# (or: pip install -r requirements.txt)

# Optional: LLM reasoning via OpenRouter
export OPENROUTER_API_KEY=sk-or-...

python main.py            # or: uvicorn main:app --reload
```

### Dashboard
Open **http://localhost:8000/dashboard** (refresh-on-demand — click to re-run).

### API
| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/ingest` | POST | profile file, agent picks loader, ingest, return row-free metadata |
| `/eda/{source}` | GET | EDA report (row-free statistics only) |
| `/train` | POST | EDA → feature selection → train, cached by file hash |
| `/predict` | POST | score anomalies + explain top contributing features |
| `/cache/status` | GET | show cached models + training caches |
| `/datasets` | GET | list available datasets |

**Sources:** `hdfs_v1`, `bgl`, `openstack` (+ any other dataset via agent-chosen loaders).

**Request shape (POST /predict):**
```json
{ "source": "hdfs_v1", "file_path": "/path/to/logs.log",
  "target_column": null, "row_index": 42 }
```

**Response:** anomaly score + `top_contributing_features` per flagged row.

---

## What the agent does

LangGraph **multi-agent graph** (`agents/graph.py`):

```
profile → ingest → eda → feature_selection → training → inference
```

1. **Profiling / ingestion** (`data_ingestion/`, `tools/ingestion`)
   - Profiles the file (extension, header, sample lines, size)
   - The agent picks a loader (`parquet`, `csv`, `jsonl`, `raw_log`, …)
   - **Per-dataset adapters** (`data_ingestion/adapters/`): HDFS v1,
     BGL, OpenStack raw logs → canonical contract
     `events(ts, entity_id, template_id, severity, component, params)`,
     `entities`, `profile`
   - Structured files (CSV / Parquet / JSONL / JSON) → agent-chosen loader
   - **Raw rows are never sent to the LLM** — only column names, dtypes,
     missing counts, statistics, sample lines

2. **EDA agent** (`agents/eda_agent.py`, `tools/eda`)
   - Column profile, correlation matrix, missing summary, cardinality
   - Numeric vs categorical, high-missing, high-cardinality
   - Optional LLM reasoning over column names (OpenRouter; safe fallback)

3. **Feature selection agent** (`agents/feature_selection_agent.py`,
   `tools/feature_selection`)
   - Drop high-missing / high-cardinality / highly-correlated columns
   - Univariate selection (f_classif, mutual_info, chi²)
   - **LightGBM gain-based importance** ranking
   - Supervised mode (target present) / unsupervised mode (no labels)
   - **Both** auto-select + per-source `include` / `exclude` override config

4. **Training agent** (`agents/training_agent.py`, `tools/training`)
   - **Agent picks model type from EDA / data shape.** `model_type="auto"`
     or pick any model explicitly.

   **Supervised** (labels present):
   `lightgbm`, `xgboost`, `random_forest`, `extra_trees`,
   `gradient_boosting`, `hist_gradient_boosting`, `logistic_regression`,
   `decision_tree`, `gaussian_nb`, `knn`

   **Unsupervised** (no labels):
   `isolation_forest`, `one_class_svm`, `local_outlier_factor`,
   `elliptic_envelope`, `pca_reconstruction`, `kmeans_distance`,
   `gaussian_mixture`, `torch_autoencoder` (PyTorch)

   - **Interpretable-first**; **LightGBM preferred** when available.
   - Feature importance for `feature_importances_` / `coef_` models;
     top contributing features returned per flagged row.
   - Evaluation (supervised): accuracy, F1-macro, ROC-AUC.

5. **Inference agent** (`agents/inference_agent.py`, `tools/inference`)
   - Retrieves cached model, scores anomalies, returns
     **score + top contributing features** for flagged rows

### Caching
- **File-hash auto-invalidation** (SHA-256). Re-ingesting an unchanged
  dataset reuses cached EDA + trained model; a changed file re-triggers
  EDA + retraining.
- Cache keys include file hash + source + target + selected features.
- `model_type` choice does not invalidate the cache.
- Models persisted in `models/`; training cache in `.cache/`.

---

## Directory structure

```
logpulse/
├── agents/              # LangGraph multi-agent nodes + graph
│   ├── eda_agent.py
│   ├── feature_selection_agent.py
│   ├── training_agent.py
│   ├── inference_agent.py
│   ├── llm_client.py    # OpenRouter LLM client
│   └── graph.py         # StateGraph wiring
├── data_ingestion/      # ingestion + canonical contract
│   ├── loader.py        # DataIngestion, FileProfiler, DynamicLoader
│   ├── contract.py      # events / entities / profile contract
│   └── adapters/        # per-dataset adapters (HDFS, BGL, OpenStack)
├── tools/               # classified toolbox exposed to agents
│   ├── ingestion/
│   ├── eda/
│   ├── feature_selection/
│   ├── training/
│   └── inference/
├── api/                 # FastAPI app + dashboard
│   ├── main.py
│   └── dashboard/templates/index.html
├── models/              # cached trained models
├── datasets/            # hdfs_v1/ bgl/ openstack/
├── config/              # settings
├── scripts/             # synthetic test data generator
├── tests/
├── main.py
├── requirements.txt
└── README.md
```

## LLM agent
Set `OPENROUTER_API_KEY` for LLM reasoning over column metadata.
Without it, agents fall back to deterministic heuristics. **No raw
dataset rows are ever sent to the LLM.**

## Deployment
Not yet configured. Run locally with `uvicorn`. (Docker / cloud
deployment intentionally skipped.)
