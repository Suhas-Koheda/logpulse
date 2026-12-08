"""Agent-driven data ingestion.

Instead of hardcoded rules, the LangGraph agent inspects a file
(extension, header, sample lines) and decides how to load it.
Raw rows never leave the server — only column names, dtypes, and
statistics are exposed to the LLM.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from config.settings import CACHE_DIR, DATASETS_DIR, SUPPORTED_DATASETS


@dataclass
class FileProfile:
    """Lightweight profile of a file — agent uses this to pick a loader."""

    path: str
    extension: str
    size_bytes: int
    first_line: Optional[str]
    sample_lines: List[str]
    detected_delimiter: Optional[str]
    looks_like_jsonl: bool
    looks_like_parquet: bool
    looks_like_raw_log: bool
    suggested_loader: str
    suggested_target_column: Optional[str] = None


@dataclass
class DatasetInfo:
    """Metadata about an ingested dataset (never raw rows)."""

    name: str
    source: str
    shape: tuple[int, int]
    columns: List[str]
    dtypes: Dict[str, str]
    missing_counts: Dict[str, int]
    row_count: int
    file_hash: str
    cached_at: str
    loader_used: str
    target_column: Optional[str] = None


class FileProfiler:
    """Profiles a file so the agent can decide how to load it."""

    @staticmethod
    def profile(file_path: str | Path) -> FileProfile:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        extension = path.suffix.lower()
        size_bytes = path.stat().st_size

        # Peek at first bytes / lines without loading whole file
        first_line: Optional[str] = None
        sample_lines: List[str] = []
        looks_like_jsonl = False
        looks_like_parquet = False
        looks_like_raw_log = False
        detected_delimiter: Optional[str] = None

        # Parquet is binary — detect by extension only
        if extension == ".parquet":
            looks_like_parquet = True
            suggested_loader = "parquet"
        elif extension == ".csv":
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                first_line = f.readline().rstrip("\n")
                for _ in range(5):
                    line = f.readline()
                    if not line:
                        break
                    sample_lines.append(line.rstrip("\n"))
            detected_delimiter = FileProfiler._detect_delimiter(first_line or "")
            looks_like_jsonl = first_line and first_line.lstrip().startswith("{")
            suggested_loader = "jsonl" if looks_like_jsonl else "csv"
        elif extension in (".jsonl", ".json"):
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                first_line = f.readline().rstrip("\n")
                for _ in range(5):
                    line = f.readline()
                    if not line:
                        break
                    sample_lines.append(line.rstrip("\n"))
            looks_like_jsonl = True
            suggested_loader = "jsonl"
        else:
            # .txt, .log, or no extension — treat as raw log
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                first_line = f.readline().rstrip("\n")
                for _ in range(5):
                    line = f.readline()
                    if not line:
                        break
                    sample_lines.append(line.rstrip("\n"))
            looks_like_raw_log = True
            suggested_loader = "raw_log"

        # Try to guess target column from header
        suggested_target = None
        if first_line:
            header = first_line.lower()
            for candidate in ["label", "target", "anomaly", "is_anomaly", "class", "y"]:
                if candidate in header.split(FileProfiler._delim_char(detected_delimiter or ",")):
                    suggested_target = candidate
                    break

        return FileProfile(
            path=str(path),
            extension=extension,
            size_bytes=size_bytes,
            first_line=first_line,
            sample_lines=sample_lines,
            detected_delimiter=detected_delimiter,
            looks_like_jsonl=looks_like_jsonl,
            looks_like_parquet=looks_like_parquet,
            looks_like_raw_log=looks_like_raw_log,
            suggested_loader=suggested_loader,
            suggested_target_column=suggested_target,
        )

    @staticmethod
    def _detect_delimiter(first_line: str) -> Optional[str]:
        for delim in [",", "\t", "|", ";", " "]:
            if delim in first_line:
                return delim
        return None

    @staticmethod
    def _delim_char(delimiter: Optional[str]) -> str:
        return delimiter if delimiter else ","


class DynamicLoader:
    """Loads a file using a loader chosen by the agent.

    The agent (via FileProfiler) tells us which loader to use. We expose
    pandas/numpy tools — the agent never receives raw rows.
    """

    @staticmethod
    def load(file_path: str | Path, loader: str) -> pd.DataFrame:
        path = Path(file_path)
        loader = loader.lower()

        if loader == "parquet":
            return pd.read_parquet(path)
        if loader == "csv":
            return pd.read_csv(path)
        if loader == "jsonl":
            return pd.read_json(path, lines=True)
        if loader == "raw_log":
            return DynamicLoader._load_raw_log(path)
        # Fallback: try pandas auto
        return pd.read_csv(path)

    @staticmethod
    def _load_raw_log(path: Path) -> pd.DataFrame:
        """Parse raw log lines into timestamp/host/component/level/content."""
        rows: List[Dict[str, Any]] = []
        pattern = re.compile(
            r"^(?P<timestamp>\S+)\s+(?P<host>\S+)\s+(?P<component>\S+)\s+(?P<level>\S+)\s+(?P<content>.*)$"
        )
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line.strip():
                    continue
                m = pattern.match(line)
                if m:
                    rows.append(m.groupdict())
                else:
                    rows.append({
                        "raw": line, "timestamp": None, "host": None,
                        "component": None, "level": None, "content": line,
                    })
        return pd.DataFrame(rows)


class DataIngestion:
    """Agent-driven ingestion: profile -> agent picks loader -> load -> cache."""

    def __init__(self) -> None:
        self._cache: dict[str, DatasetInfo] = {}
        self._data_cache: dict[str, pd.DataFrame] = {}
        self._target_hints: dict[str, Optional[str]] = {}

    # ------------------------------------------------------------------
    # Public API (used by LangGraph agent)
    # ------------------------------------------------------------------
    def profile_file(self, file_path: str | Path) -> FileProfile:
        """Let the agent inspect a file before deciding how to load it."""
        return FileProfiler.profile(file_path)

    def ingest(
        self,
        source: str,
        file_path: str | Path,
        loader: Optional[str] = None,
        target_column: Optional[str] = None,
    ) -> DatasetInfo:
        """Ingest using the loader chosen by the agent (or auto-detected)."""
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        file_hash = self._hash_file(file_path)
        cache_key = f"{source}:{file_hash}"

        if cache_key in self._cache:
            return self._cache[cache_key]

        # Agent decides loader; fallback to profiler suggestion
        profile = FileProfiler.profile(file_path)
        chosen_loader = loader or profile.suggested_loader
        chosen_target = target_column or profile.suggested_target_column

        df, loader_used = self._load(
            source=source,
            file_path=file_path,
            chosen_loader=chosen_loader,
        )

        info = DatasetInfo(
            name=file_path.name,
            source=source,
            shape=df.shape,
            columns=list(df.columns),
            dtypes={col: str(dtype) for col, dtype in df.dtypes.items()},
            missing_counts={col: int(df[col].isna().sum()) for col in df.columns},
            row_count=len(df),
            file_hash=file_hash,
            cached_at=self._now(),
            loader_used=loader_used,
            target_column=chosen_target,
        )

        # Persist parquet for fast re-load
        ds_dir = DATASETS_DIR / source
        ds_dir.mkdir(parents=True, exist_ok=True)
        parquet_path = ds_dir / f"{file_path.stem}.parquet"
        df.to_parquet(parquet_path, index=False)

        self._cache[cache_key] = info
        self._data_cache[cache_key] = df
        self._target_hints[cache_key] = chosen_target
        return info

    def _load(
        self, source: str, file_path: Path, chosen_loader: str
    ) -> tuple[pd.DataFrame, str]:
        """Dispatch per-source adapters for raw logs; agent-chosen loader otherwise."""
        extension = file_path.suffix.lower()
        structured = extension in (".csv", ".parquet", ".jsonl", ".json")

        if source in ("hdfs_v1", "bgl", "openstack") and not structured:
            # Per-dataset adapter for raw log formats
            from data_ingestion.adapters import get_adapter as get_source_adapter

            adapter = get_source_adapter(source)
            store = adapter.parse(file_path)
            df = store.events_df()
            if len(df) == 0:
                raise ValueError(
                    f"{source} adapter produced no events from {file_path}"
                )
            return df, f"{adapter.source_name}_adapter"

        # Generic agent-chosen loader for any other dataset
        df = DynamicLoader.load(file_path, chosen_loader)
        return df, chosen_loader

    def get_dataframe(self, source: str, file_hash: str) -> pd.DataFrame:
        """Retrieve cached DataFrame (server-side only, not sent to LLM)."""
        cache_key = f"{source}:{file_hash}"
        if cache_key in self._data_cache:
            return self._data_cache[cache_key]

        ds_dir = DATASETS_DIR / source
        for pq_file in ds_dir.glob("*.parquet"):
            df = pd.read_parquet(pq_file)
            self._data_cache[cache_key] = df
            return df

        raise FileNotFoundError(f"No cached data for {source}:{file_hash}")

    def get_target_hint(self, source: str, file_hash: str) -> Optional[str]:
        return self._target_hints.get(f"{source}:{file_hash}")

    def list_available(self) -> List[str]:
        available: List[str] = []
        for source in SUPPORTED_DATASETS:
            ds_dir = DATASETS_DIR / source
            if ds_dir.exists() and any(ds_dir.iterdir()):
                available.append(source)
        return available

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------
    @staticmethod
    def _hash_file(path: Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest()[:16]

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()
