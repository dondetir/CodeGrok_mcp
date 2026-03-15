"""
memorylens.stores.base
=======================
Abstract interface that all memory store adapters must implement.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class MemoryStore(ABC):
    """
    Minimal interface expected by WriteGuard and all action executors.

    Concrete adapters: ChromaDBStore
    """

    @abstractmethod
    def add(self, documents: list[str], ids: list[str], metadatas: list[dict]) -> None:
        """Insert new memory documents."""

    @abstractmethod
    def update(self, ids: list[str], metadatas: list[dict]) -> None:
        """Update metadata of existing documents."""

    @abstractmethod
    def delete(self, ids: list[str]) -> None:
        """Delete documents by ID."""

    @abstractmethod
    def query(
        self,
        query_embeddings: list[list[float]] | None = None,
        query_texts: list[str] | None = None,
        n_results: int = 5,
        where: dict | None = None,
    ) -> dict[str, Any]:
        """
        Semantic similarity search.

        Returns a dict with at least:
            "ids":       [[id1, id2, ...]]
            "documents": [[text1, text2, ...]]
            "metadatas": [[meta1, meta2, ...]]
            "distances": [[dist1, dist2, ...]]
        """

    @abstractmethod
    def get(self, ids: list[str]) -> dict[str, Any]:
        """Fetch documents by exact ID."""

    @abstractmethod
    def count(self) -> int:
        """Return the number of stored memories."""
