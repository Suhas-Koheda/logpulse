"""Configuration settings for LogPulse."""

import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PROJECT_ROOT / "datasets"
MODELS_DIR = PROJECT_ROOT / "models"
CACHE_DIR = PROJECT_ROOT / ".cache"

# Dataset names supported
SUPPORTED_DATASETS = ["hdfs_v1", "bgl", "openstack"]

# Model settings
DEFAULT_MODEL_TYPE = "lightgbm"
CACHE_TTL_SECONDS = 86400  # 24 hours

# EDA settings
MAX_CARDINALITY_FOR_CATEGORICAL = 50
MISSING_THRESHOLD = 0.5

# API settings
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))

# Ensure directories exist
CACHE_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
for ds in SUPPORTED_DATASETS:
    (DATASETS_DIR / ds).mkdir(parents=True, exist_ok=True)
