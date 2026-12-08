"""Canonical contract for log datasets.

Every dataset, regardless of source (HDFS v1, BGL, OpenStack, ...), is
normalized into these tables:

  events(ts, entity_id, template_id, severity, component, params)
  entities(entity_id, start_ts, end_ts, label?)
  labels (optional)
  profile.json  -- what the dataset has (labels? IDs? time span? severity?)

Agents and tools never see HDFS/BGL specifics. The adapter declares the
grouping mode (session vs sliding-window) and tools branch on it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class Event:
    """A single normalized log event."""
    ts: str                      # ISO timestamp
    entity_id: str               # HDFS block id / OpenStack instance / BGL node
    template_id: str             # parsed log template (e.g. "E26")
    severity: str                # INFO / WARN / ERROR / ...
    component: str               # service / component name
    params: Dict[str, Any] = field(default_factory=dict)  # key-value params


@dataclass
class Entity:
    """An entity = session (HDFS block, OpenStack instance) or sliding window."""
    entity_id: str
    start_ts: str
    end_ts: str
    label: Optional[str] = None  # anomaly / normal, if available


@dataclass
class DatasetProfile:
    """profile.json -- what the dataset contains."""
    source: str                  # hdfs_v1 | bgl | openstack | custom
    grouping_mode: str           # session | sliding_window
    has_labels: bool
    has_entity_ids: bool
    time_span: Optional[Dict[str, str]]  # {start, end}
    severity_levels: List[str]
    components: List[str]
    n_events: int
    n_entities: int
    templates: List[str]
    label_column: Optional[str] = None
    ts_column: Optional[str] = None
    entity_column: Optional[str] = None


class ContractStore:
    """In-memory contract tables for one dataset.

    This is the single source of truth. Adapters write into it; agents and
    tools read from it. Raw log lines never leave this store.
    """

    def __init__(self) -> None:
        self.events: List[Event] = []
        self.entities: List[Entity] = []
        self.profile: Optional[DatasetProfile] = None
        self.file_hash: Optional[str] = None

    # ------------------------------------------------------------------
    # Query helpers used by tools
    # ------------------------------------------------------------------
    def events_df(self):
        import pandas as pd
        rows = [
            {
                "ts": e.ts,
                "entity_id": e.entity_id,
                "template_id": e.template_id,
                "severity": e.severity,
                "component": e.component,
                **e.params,
            }
            for e in self.events
        ]
        return pd.DataFrame(rows)

    def entities_df(self):
        import pandas as pd
        rows = [
            {"entity_id": e.entity_id, "start_ts": e.start_ts, "end_ts": e.end_ts,
             "label": e.label}
            for e in self.entities
        ]
        return pd.DataFrame(rows)

    def events_for_entity(self, entity_id: str) -> List[Event]:
        return [e for e in self.events if e.entity_id == entity_id]

    def events_before(self, ts: str) -> List[Event]:
        """Point-in-time: events strictly before timestamp ts (leakage guard)."""
        return [e for e in self.events if e.ts < ts]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_events": len(self.events),
            "n_entities": len(self.entities),
            "profile": self.profile.__dict__ if self.profile else None,
            "file_hash": self.file_hash,
        }
