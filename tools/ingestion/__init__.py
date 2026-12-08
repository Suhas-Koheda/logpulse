"""Ingestion tools — profile files, load data, compute hashes.

Used by the LangGraph agent to inspect a file (extension, header, sample
lines) and decide which loader to use. Raw rows never leave the server.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd


@dataclass
class FileProfile:
    """Lightweight file profile — agent uses this to pick a loader."""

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


class IngestionTools:
    """Tools for profiling and loading datasets (agent-driven)."""

    # ------------------------------------------------------------------
    # Profiling (agent inspects file before loading)
    # ------------------------------------------------------------------
    @staticmethod
    def profile_file(file_path: str | Path) -> FileProfile:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        extension = path.suffix.lower()
        size_bytes = path.stat().st_size

        first_line: Optional[str] = None
        sample_lines: List[str] = []
        looks_like_jsonl = False
        looks_like_parquet = False
        looks_like_raw_log = False
        detected_delimiter: Optional[str] = None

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
            detected_delimiter = IngestionTools._detect_delimiter(first_line or "")
            looks_like_jsonl = bool(first_line and first_line.lstrip().startswith("{"))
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

        suggested_target = None
        if first_line:
            delim = detected_delimiter or ","
            header = first_line.lower()
            for candidate in ["label", "target", "anomaly", "is_anomaly", "class", "y"]:
                if candidate in header.split(delim):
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

    # ------------------------------------------------------------------
    # Loading (agent-chosen loader)
    # ------------------------------------------------------------------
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
            return IngestionTools._load_raw_log(path)
        return pd.read_csv(path)  # fallback

    @staticmethod
    def _load_raw_log(path: Path) -> pd.DataFrame:
        rows: List[Dict[str, Any]] = []
        pattern = re.compile(
            r"^(?P<timestamp>\S+)\s+(?P<host>\S+)\s+(?P<component>\S+)\s+"
            r"(?P<level>\S+)\s+(?P<content>.*)$"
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

    # ------------------------------------------------------------------
    # Hashing (cache invalidation)
    # ------------------------------------------------------------------
    @staticmethod
    def hash_file(path: str | Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest()[:16]

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------
    @staticmethod
    def _detect_delimiter(first_line: str) -> Optional[str]:
        for delim in [",", "\t", "|", ";", " "]:
            if delim in first_line:
                return delim
        return None
