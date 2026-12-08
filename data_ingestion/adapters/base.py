"""Per-dataset adapters for log datasets.

Each dataset source (HDFS v1, BGL, OpenStack) parses raw logs into the
canonical contract:

  events(ts, entity_id, template_id, severity, component, params)
  entities(entity_id, start_ts, end_ts, label?)
  profile.json

The adapter declares grouping_mode (session | sliding_window).
Tools branch on grouping_mode.
"""

from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from data_ingestion.contract import Event, Entity, DatasetProfile, ContractStore


class BaseAdapter(ABC):
    source_name: str
    grouping_mode: str  # "session" | "sliding_window"

    @abstractmethod
    def can_handle(self, file_path: Path) -> bool:
        ...

    @abstractmethod
    def parse(self, file_path: Path) -> ContractStore:
        ...

    # ------------------------------------------------------------------
    # Helpers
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

    def _build_profile(
        self,
        store: ContractStore,
        file_path: Path,
        has_labels: bool,
        has_entity_ids: bool,
        label_column: Optional[str] = None,
        ts_column: Optional[str] = None,
        entity_column: Optional[str] = None,
    ) -> DatasetProfile:
        events_df = store.events_df()
        severity_levels = (
            sorted(events_df["severity"].dropna().unique().tolist())
            if "severity" in events_df.columns
            else []
        )
        components = (
            sorted(events_df["component"].dropna().unique().tolist())
            if "component" in events_df.columns
            else []
        )
        templates = (
            sorted(events_df["template_id"].dropna().unique().tolist())
            if "template_id" in events_df.columns
            else []
        )

        time_span = None
        if "ts" in events_df.columns and len(events_df):
            ts = pd.to_datetime(events_df["ts"], errors="coerce").dropna()
            if len(ts):
                time_span = {"start": str(ts.min()), "end": str(ts.max())}

        store.file_hash = self._hash_file(file_path)

        return DatasetProfile(
            source=self.source_name,
            grouping_mode=self.grouping_mode,
            has_labels=has_labels,
            has_entity_ids=has_entity_ids,
            time_span=time_span,
            severity_levels=severity_levels,
            components=components,
            n_events=len(store.events),
            n_entities=len(store.entities),
            templates=templates,
            label_column=label_column,
            ts_column=ts_column,
            entity_column=entity_column,
        )


# ======================================================================
# HDFS v1 adapter — session grouping (block_id = entity)
# ======================================================================
class HDFSAdapter(BaseAdapter):
    source_name = "hdfs_v1"
    grouping_mode = "session"

    _line_re = re.compile(
        r"^(?P<date>\d{4}-\d{2}-\d{2})\s+(?P<time>\d{2}:\d{2}:\d{2},\d{3})\s+"
        r"(?P<level>\w+)\s+(?P<component>\S+):\s+(?P<content>.*)$"
    )
    _block_re = re.compile(r"blk_-?\d+")

    def can_handle(self, file_path: Path) -> bool:
        return file_path.suffix.lower() in (".log", ".txt", "")

    def parse(self, file_path: Path) -> ContractStore:
        store = ContractStore()
        events: List[Event] = []

        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line.strip():
                    continue
                m = self._line_re.match(line)
                if not m:
                    events.append(Event(
                        ts="", entity_id="", template_id="RAW",
                        severity="UNKNOWN", component="",
                        params={"raw": line},
                    ))
                    continue
                ts = f"{m.group('date')} {m.group('time')}"
                content = m.group("content")

                block_ids = self._block_re.findall(content)
                entity_id = block_ids[0] if block_ids else "unknown"
                template_id = self._anonymize(content)

                events.append(Event(
                    ts=ts,
                    entity_id=entity_id,
                    template_id=template_id,
                    severity=m.group("level"),
                    component=m.group("component"),
                    params={"content": content},
                ))

        store.events = events
        store.entities = self._build_entities(events)
        store.profile = self._build_profile(
            store, file_path,
            has_labels=False,
            has_entity_ids=True,
            ts_column="ts",
            entity_column="entity_id",
        )
        return store

    def _build_entities(self, events: List[Event]) -> List[Entity]:
        entity_ids = sorted({e.entity_id for e in events if e.entity_id != "unknown"})
        entities: List[Entity] = []
        for eid in entity_ids:
            evs = [e for e in events if e.entity_id == eid]
            ts_vals = [e.ts for e in evs if e.ts]
            entities.append(Entity(
                entity_id=eid,
                start_ts=min(ts_vals) if ts_vals else "",
                end_ts=max(ts_vals) if ts_vals else "",
            ))
        return entities

    @staticmethod
    def _anonymize(content: str) -> str:
        t = re.sub(r"blk_-?\d+", "BLK_ID", content)
        t = re.sub(r"\d+", "NUM", t)
        t = re.sub(r"\d{1,3}(\.\d{1,3}){3}", "IP_ADDR", t)
        return t.strip()[:80]


# ======================================================================
# BGL adapter — sliding_window grouping (node = entity)
# ======================================================================
class BGLAdapter(BaseAdapter):
    source_name = "bgl"
    grouping_mode = "sliding_window"

    _line_re = re.compile(
        r"^(?P<date>\d{4}-\d{2}-\d{2})\s+(?P<time>\d{2}:\d{2}:\d{2})\s+"
        r"(?P<level>\w+)\s+(?P<component>\S+)\s+(?P<content>.*)$"
    )
    _node_re = re.compile(r"(?:Node|node)\s+(\d+)")

    def can_handle(self, file_path: Path) -> bool:
        return file_path.suffix.lower() in (".log", ".txt", "")

    def parse(self, file_path: Path) -> ContractStore:
        store = ContractStore()
        events: List[Event] = []

        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line.strip():
                    continue
                m = self._line_re.match(line)
                if not m:
                    events.append(Event(
                        ts="", entity_id="", template_id="RAW",
                        severity="UNKNOWN", component="",
                        params={"raw": line},
                    ))
                    continue
                ts = f"{m.group('date')} {m.group('time')}"
                content = m.group("content")

                node_ids = self._node_re.findall(content)
                entity_id = f"node_{node_ids[0]}" if node_ids else "unknown"
                template_id = self._anonymize(content)

                events.append(Event(
                    ts=ts,
                    entity_id=entity_id,
                    template_id=template_id,
                    severity=m.group("level"),
                    component=m.group("component"),
                    params={"content": content},
                ))

        store.events = events
        store.entities = self._build_entities(events)
        store.profile = self._build_profile(
            store, file_path,
            has_labels=False,
            has_entity_ids=True,
            ts_column="ts",
            entity_column="entity_id",
        )
        return store

    def _build_entities(self, events: List[Event]) -> List[Entity]:
        entity_ids = sorted({e.entity_id for e in events if e.entity_id != "unknown"})
        entities: List[Entity] = []
        for eid in entity_ids:
            evs = [e for e in events if e.entity_id == eid]
            ts_vals = [e.ts for e in evs if e.ts]
            entities.append(Entity(
                entity_id=eid,
                start_ts=min(ts_vals) if ts_vals else "",
                end_ts=max(ts_vals) if ts_vals else "",
            ))
        return entities

    @staticmethod
    def _anonymize(content: str) -> str:
        t = re.sub(r"(?i)node\s+\d+", "NODE_ID", content)
        t = re.sub(r"\d+", "NUM", t)
        t = re.sub(r"\d{1,3}(\.\d{1,3}){3}", "IP_ADDR", t)
        return t.strip()[:80]


# ======================================================================
# OpenStack adapter — session grouping (instance_id = entity)
# ======================================================================
class OpenStackAdapter(BaseAdapter):
    source_name = "openstack"
    grouping_mode = "session"

    _line_re = re.compile(
        r"^(?P<ts>\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}[,\.]?\d*)\s+"
        r"(?P<level>\w+)\s+(?P<component>\S+)(?:\s+\[(?P<pid>\d+)\])?\s*"
        r"(?P<content>.*)$"
    )
    _instance_re = re.compile(r"(?:instance|server)[\s_-]+([\w-]+)", re.I)

    def can_handle(self, file_path: Path) -> bool:
        return file_path.suffix.lower() in (".log", ".txt", "")

    def parse(self, file_path: Path) -> ContractStore:
        store = ContractStore()
        events: List[Event] = []

        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line.strip():
                    continue
                m = self._line_re.match(line)
                if not m:
                    events.append(Event(
                        ts="", entity_id="", template_id="RAW",
                        severity="UNKNOWN", component="",
                        params={"raw": line},
                    ))
                    continue
                ts = m.group("ts")
                content = m.group("content")

                inst_ids = self._instance_re.findall(content)
                entity_id = inst_ids[0] if inst_ids else "unknown"
                template_id = self._anonymize(content)

                events.append(Event(
                    ts=ts,
                    entity_id=entity_id,
                    template_id=template_id,
                    severity=m.group("level"),
                    component=m.group("component"),
                    params={"content": content, "pid": m.group("pid")},
                ))

        store.events = events
        store.entities = self._build_entities(events)
        store.profile = self._build_profile(
            store, file_path,
            has_labels=False,
            has_entity_ids=True,
            ts_column="ts",
            entity_column="entity_id",
        )
        return store

    def _build_entities(self, events: List[Event]) -> List[Entity]:
        entity_ids = sorted({e.entity_id for e in events if e.entity_id != "unknown"})
        entities: List[Entity] = []
        for eid in entity_ids:
            evs = [e for e in events if e.entity_id == eid]
            ts_vals = [e.ts for e in evs if e.ts]
            entities.append(Entity(
                entity_id=eid,
                start_ts=min(ts_vals) if ts_vals else "",
                end_ts=max(ts_vals) if ts_vals else "",
            ))
        return entities

    @staticmethod
    def _anonymize(content: str) -> str:
        t = re.sub(r"\d+", "NUM", content)
        t = re.sub(r"\d{1,3}(\.\d{1,3}){3}", "IP_ADDR", t)
        t = re.sub(r"[\w-]+-[\w-]+-[\w-]+-[\w-]+-[\w-]+", "UUID", t)
        return t.strip()[:80]


# ======================================================================
# Registry
# ======================================================================
_ADAPTERS: Dict[str, BaseAdapter] = {
    "hdfs_v1": HDFSAdapter(),
    "bgl": BGLAdapter(),
    "openstack": OpenStackAdapter(),
}


def get_adapter(source: str) -> BaseAdapter:
    if source not in _ADAPTERS:
        raise ValueError(f"Unknown source: {source}. Available: {list(_ADAPTERS)}")
    return _ADAPTERS[source]
