"""Per-dataset adapters (HDFS v1, BGL, OpenStack)."""

from data_ingestion.adapters.base import (
    BaseAdapter,
    HDFSAdapter,
    BGLAdapter,
    OpenStackAdapter,
    get_adapter,
)

__all__ = ["BaseAdapter", "HDFSAdapter", "BGLAdapter", "OpenStackAdapter", "get_adapter"]
