"""Connector interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass
class DatasetRef:
    name: str  # suggested warehouse table name (not yet sanitized)
    original: str  # human name: sheet, table, collection
    meta: dict[str, Any] = field(default_factory=dict)


class ConnectorError(Exception):
    pass


class Connector(ABC):
    kind: str = "base"

    def __init__(self, location: str, options: dict | None = None, secret: str | None = None):
        self.location = location
        self.options = options or {}
        self.secret = secret

    @abstractmethod
    def test(self) -> None:
        """Raise ConnectorError if the source is not reachable / readable."""

    @abstractmethod
    def list_datasets(self) -> list[DatasetRef]: ...

    @abstractmethod
    def read(self, ref: DatasetRef, limit: int | None = None, chunk_rows: int = 50_000) -> Iterator[pd.DataFrame]:
        """Yield DataFrame chunks."""

    def fingerprint(self, ref: DatasetRef) -> str | None:
        """Cheap change-detection token for incremental refresh."""
        return None

    def close(self) -> None:
        pass
