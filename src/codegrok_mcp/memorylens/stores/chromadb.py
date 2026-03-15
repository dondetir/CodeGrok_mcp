"""
memorylens.stores.chromadb
===========================
ChromaDB adapter for MemoryLens.

Supports two URI forms:
  "chromadb://./path/to/db"    — persistent on-disk collection
  "chromadb://:memory:"        — ephemeral in-memory collection (testing)

Usage:
    store = ChromaDBStore.from_uri("chromadb://./my_memories")
    # or pass an existing chromadb.Collection directly:
    store = ChromaDBStore(collection)
"""

from __future__ import annotations

from typing import Any

from .base import MemoryStore


class ChromaDBStore(MemoryStore):
    """Thin wrapper around a chromadb.Collection."""

    def __init__(self, collection):
        """
        Args:
            collection: A chromadb.Collection (or compatible) instance.
        """
        self._col = collection

    @classmethod
    def from_uri(cls, uri: str, collection_name: str = "memorylens") -> "ChromaDBStore":
        """
        Create a ChromaDBStore from a URI string.

        Args:
            uri:             "chromadb://./path" or "chromadb://:memory:"
            collection_name: ChromaDB collection name (default: "memorylens")
        """
        try:
            import chromadb
        except ImportError as exc:
            raise ImportError("chromadb is required: pip install chromadb") from exc

        path = uri.removeprefix("chromadb://")

        if path == ":memory:":
            client = chromadb.Client()
        else:
            client = chromadb.PersistentClient(path=path)

        collection = client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        return cls(collection)

    # ── MemoryStore interface ─────────────────────────────────────────────────

    def add(self, documents: list[str], ids: list[str], metadatas: list[dict]) -> None:
        self._col.add(documents=documents, ids=ids, metadatas=metadatas)

    def update(self, ids: list[str], metadatas: list[dict]) -> None:
        self._col.update(ids=ids, metadatas=metadatas)

    def delete(self, ids: list[str]) -> None:
        self._col.delete(ids=ids)

    def query(
        self,
        query_embeddings: list[list[float]] | None = None,
        query_texts: list[str] | None = None,
        n_results: int = 5,
        where: dict | None = None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"n_results": n_results}
        if query_embeddings is not None:
            kwargs["query_embeddings"] = query_embeddings
        if query_texts is not None:
            kwargs["query_texts"] = query_texts
        if where is not None:
            kwargs["where"] = where
        return self._col.query(**kwargs)

    def get(self, ids: list[str]) -> dict[str, Any]:
        return self._col.get(ids=ids)

    def count(self) -> int:
        return self._col.count()

    # ── Pass-through for direct ChromaDB usage ────────────────────────────────

    @property
    def collection(self):
        """Direct access to the underlying chromadb.Collection."""
        return self._col
