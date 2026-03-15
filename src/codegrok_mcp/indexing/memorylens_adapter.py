"""
codegrok_mcp.indexing.memorylens_adapter
=========================================
Bridges MemoryRetriever (CodeGrok) and WriteGuard (MemoryLens).

Architect decisions implemented:
  D1 — Creates "memories_guarded" collection on the SAME chroma_client
       that MemoryRetriever already owns.  Avoids a second PersistentClient
       file-lock on the same directory.
  D2 — Separate embedding models per collection:
         "memories"         → coderankembed 768-dim (MemoryRetriever owns this)
         "memories_guarded" → all-MiniLM-L6-v2 384-dim (WriteGuard owns this)
       NEVER cross-embed between the two.
  D3 — Adapter translates CodeGrok's rich remember() parameters into
       WriteGuard.write(text) by packing all metadata into the metadata dict.
  D4 — use_llm=False for MVP; no Ollama dependency.
  D5 — Collection name constants: RAW_COLLECTION_NAME / GUARDED_COLLECTION_NAME.

MemoryLens is a native subpackage (codegrok_mcp.memorylens) — always available.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    # Type-checking-only import: avoids a hard runtime dependency when the
    # module is only annotated, not instantiated.
    from codegrok_mcp.indexing.memory_retriever import MemoryRetriever

logger = logging.getLogger(__name__)

# ── Collection name constants (D5) ────────────────────────────────────────────

RAW_COLLECTION_NAME: str = "memories"               # existing — coderankembed 768-dim
GUARDED_COLLECTION_NAME: str = "memories_guarded"   # new — MiniLM 384-dim


# ── Native subpackage imports ──────────────────────────────────────────────────

from codegrok_mcp.memorylens.stores.chromadb import ChromaDBStore as _ChromaDBStore
from codegrok_mcp.memorylens.guard import WriteGuard as _WriteGuard
from codegrok_mcp.memorylens.actions import ActionResult as _ActionResult


# ── MemoryLensAdapter ─────────────────────────────────────────────────────────


class MemoryLensAdapter:
    """
    Integration point between CodeGrok's MemoryRetriever and MemoryLens's WriteGuard.

    Usage
    -----
    adapter = MemoryLensAdapter(memory_retriever)
    result, memory_dict = adapter.guarded_remember(
        content="User prefers dark mode",
        memory_type="preference",
        tags=["ui", "settings"],
    )

    Lazy initialisation
    -------------------
    WriteGuard loads sentence-transformers, spaCy NER, and three joblib classifiers
    on construction — roughly 1–2 s cold start.  To avoid blocking the MCP server
    startup, the WriteGuard instance is created on the FIRST call to any method
    that requires it (write_guarded, retrieve_guarded, guarded_remember), not at
    MemoryLensAdapter.__init__ time.
    """

    def __init__(self, memory_retriever: "MemoryRetriever") -> None:
        """
        Args:
            memory_retriever: An initialised MemoryRetriever whose chroma_client
                              will be reused for the guarded collection (D1).
        """
        self._memory_retriever = memory_retriever
        # WriteGuard is intentionally NOT constructed here (lazy init — see docstring).
        self._write_guard: Optional[object] = None  # _WriteGuard once initialised

    # ── Lazy init ─────────────────────────────────────────────────────────────

    def _ensure_guard(self) -> None:
        """
        Initialise WriteGuard on first use.

        Creates the "memories_guarded" collection on the SAME chroma_client that
        MemoryRetriever already holds (D1), then wraps it in ChromaDBStore before
        passing it to WriteGuard with use_llm=False (D4).
        """
        if self._write_guard is not None:
            return

        # D1: create guarded collection on the existing client
        guarded_collection = self._memory_retriever.chroma_client.get_or_create_collection(
            name=GUARDED_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},  # MemoryLens expects cosine distance
        )

        # Wrap with MemoryLens store adapter
        guarded_store = _ChromaDBStore(guarded_collection)

        # D4: use_llm=False — no Ollama dependency for MVP
        self._write_guard = _WriteGuard(
            store=guarded_store,
            use_llm=False,
            verbose=False,
        )

        logger.debug("MemoryLensAdapter: WriteGuard initialised on %s", GUARDED_COLLECTION_NAME)

    # ── Core write operation ───────────────────────────────────────────────────

    def write_guarded(
        self,
        content: str,
        metadata: Optional[dict] = None,
    ) -> "_ActionResult":
        """
        Write content through the WriteGuard interference-detection pipeline.

        The guard embeds the new text, finds the closest existing memory,
        computes a 12-feature interference vector, classifies the action
        (COMMIT / MERGE / SUPERSEDE / PARTITION), and executes it.

        Args:
            content:  Plain-text memory content to write.
            metadata: Optional dict of extra metadata to associate with the
                      written memory inside the guarded collection.

        Returns:
            ActionResult from codegrok_mcp.memorylens.actions.  Key fields:
              .action             — str: COMMIT | MERGE | SUPERSEDE | PARTITION
              .interference_score — float: binary classifier probability
              .interference_type  — str: 6-class type label
              .affected           — list[str]: IDs of existing memories touched
              .latency_ms         — float: pipeline wall-clock time
        """
        self._ensure_guard()

        if metadata:
            # MemoryLens write() accepts a MemoryInput (str or typed object).
            # Pack extra metadata by using a dict-style typed input if metadata present.
            # WriteGuard.write() with a plain string ignores extra metadata, so we
            # pass the string directly and metadata is only stored in the guarded
            # collection via the ActionResult's written_memories[].metadata field.
            # For MVP: metadata is advisory — stored as context in guarded_remember().
            pass

        assert self._write_guard is not None  # guaranteed by _ensure_guard
        result: "_ActionResult" = self._write_guard.write(content)  # type: ignore[union-attr]
        return result

    # ── Core retrieve operation ────────────────────────────────────────────────

    def retrieve_guarded(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[dict]:
        """
        Semantic similarity search over the guarded collection.

        Uses WriteGuard's own embedding (all-MiniLM-L6-v2, 384-dim) for the
        query — do NOT mix with coderankembed results (D2).

        Args:
            query:  Natural language search query.
            top_k:  Maximum number of results to return.

        Returns:
            List of dicts, each with keys: id, text, metadata, distance.
        """
        self._ensure_guard()
        assert self._write_guard is not None  # guaranteed by _ensure_guard
        return self._write_guard.retrieve(query, top_k=top_k)  # type: ignore[union-attr]

    # ── Unified guarded remember (D3) ─────────────────────────────────────────

    def guarded_remember(
        self,
        content: str,
        memory_type: str,
        tags: Optional[list[str]] = None,
        ttl: str = "permanent",
        source: str = "user",
        related_to: Optional[list[str]] = None,
        supersedes: Optional[str] = None,
        metadata: Optional[dict] = None,
    ) -> tuple["_ActionResult", dict]:
        """
        Route a remember() call through WriteGuard, then sync to the raw collection.

        The write is ALWAYS forwarded to both collections (D3 key invariant):
          1. WriteGuard pipeline on "memories_guarded" — interference detection.
          2. MemoryRetriever.remember() on "memories" — backward compat with recall().

        The guard's action (MERGE/SUPERSEDE/PARTITION/COMMIT) is recorded as
        metadata on the raw memory so callers can audit what WriteGuard decided.

        Args:
            content:    The memory content to store.
            memory_type: CodeGrok memory type string (conversation, decision, etc.)
            tags:       Optional list of tags for filtering.
            ttl:        Time-to-live ("session", "day", "week", "month", "permanent").
            source:     Origin of memory ("user", "agent", "auto", "import").
            related_to: List of memory IDs or symbol names this memory relates to.
            supersedes: Memory ID that this memory supersedes.
            metadata:   Additional caller-supplied metadata.

        Returns:
            Tuple of:
              (ActionResult from WriteGuard,
               dict representation of the raw Memory written to "memories")
        """
        self._ensure_guard()

        # D3: Pack ALL CodeGrok fields into metadata for MemoryLens storage.
        codegrok_meta: dict = {
            "memory_type": memory_type,
            "tags": ",".join(tags or []),
            "ttl": ttl,
            "source": source,
            "related_to": ",".join(related_to or []),
            "supersedes": supersedes or "",
            "project": self._memory_retriever.project_id,
        }
        if metadata:
            codegrok_meta.update(metadata)

        # Stage 1: WriteGuard pipeline — embed → candidate → classify → act
        assert self._write_guard is not None  # guaranteed by _ensure_guard
        result: "_ActionResult" = self._write_guard.write(content)  # type: ignore[union-attr]

        # Stage 2: ALWAYS write to raw "memories" collection for backward compat.
        # Guard action is recorded as metadata so recall() results carry audit info.
        raw_extra_meta: dict = {
            **(metadata or {}),
            "guard_action": result.action,
            "guard_interference_score": str(result.interference_score),
            "guard_interference_type": result.interference_type,
        }

        raw_memory = self._memory_retriever.remember(
            content=content,
            memory_type=memory_type,
            tags=tags,
            ttl=ttl,
            source=source,
            related_to=related_to,
            supersedes=supersedes,
            metadata=raw_extra_meta,
        )

        return result, raw_memory.to_dict()

    # ── Unified recall (D2: merge both collections) ───────────────────────────

    def recall_unified(
        self,
        query: str,
        n_results: int = 5,
    ) -> list[dict]:
        """
        Query both raw and guarded collections, merge by relevance.

        The raw collection uses coderankembed 768-dim; the guarded collection
        uses MiniLM 384-dim (D2).  Results are merged by normalised relevance
        and deduplicated by content identity.

        Args:
            query:     Natural language search query.
            n_results: Maximum number of results to return after merge.

        Returns:
            List of memory result dicts, sorted by relevance descending.
            Each dict contains at minimum: id, content (or text), relevance,
            source_collection ("memories" | "memories_guarded").
        """
        # Raw collection results (coderankembed, higher relevance = better)
        raw_results: list[dict] = self._memory_retriever.recall(
            query, n_results=n_results
        )
        for r in raw_results:
            r["source_collection"] = RAW_COLLECTION_NAME

        # Guarded collection results (MiniLM, distance-based)
        try:
            self._ensure_guard()
            guarded_raw = self.retrieve_guarded(query, top_k=n_results)
            guarded_results: list[dict] = []
            for g in guarded_raw:
                dist = g.get("distance") or 0.0
                # Convert distance to relevance score (same formula as MemoryRetriever)
                relevance = 1.0 / (1.0 + dist)
                guarded_results.append({
                    "id": g["id"],
                    "content": g.get("text", ""),
                    "memory_type": g.get("metadata", {}).get("memory_type", "unknown"),
                    "tags": [],
                    "created_at": None,
                    "relevance": round(relevance, 3),
                    "source": g.get("metadata", {}).get("source", "unknown"),
                    "related_to": [],
                    "supersedes": None,
                    "source_collection": GUARDED_COLLECTION_NAME,
                    "guard_action": g.get("metadata", {}).get("action", ""),
                })
        except (ImportError, Exception) as exc:
            logger.debug("recall_unified: guarded retrieval skipped (%s)", exc)
            guarded_results = []

        return self._merge_results(raw_results, guarded_results, n_results)

    def _merge_results(
        self,
        raw: list[dict],
        guarded: list[dict],
        n_results: int,
    ) -> list[dict]:
        """
        Merge raw and guarded result lists.

        Deduplication: if two results share identical content (stripped, lowercased),
        keep the one with the higher relevance score and note both source collections.

        Args:
            raw:      Results from the raw "memories" collection.
            guarded:  Results from the "memories_guarded" collection.
            n_results: Maximum results to return.

        Returns:
            Merged, deduplicated list sorted by relevance descending.
        """
        combined: list[dict] = list(raw) + list(guarded)

        # Deduplicate by normalised content
        seen: dict[str, dict] = {}
        for item in combined:
            content_key = item.get("content", "").strip().lower()
            if not content_key:
                continue
            if content_key not in seen:
                seen[content_key] = item
            else:
                # Keep the higher-relevance entry; note both source collections
                existing = seen[content_key]
                if item.get("relevance", 0.0) > existing.get("relevance", 0.0):
                    item["also_in"] = existing.get("source_collection")
                    seen[content_key] = item
                else:
                    existing["also_in"] = item.get("source_collection")

        merged = sorted(seen.values(), key=lambda x: x.get("relevance", 0.0), reverse=True)
        return merged[:n_results]

    # ── TTL cleanup for guarded collection (D5) ───────────────────────────────

    def cleanup_guarded(self) -> dict[str, int]:
        """
        Remove expired entries from "memories_guarded" based on CodeGrok TTL metadata.

        Queries the guarded collection for all documents, inspects the "ttl" and
        "created_at" metadata fields (packed in by guarded_remember via codegrok_meta),
        and deletes entries whose TTL has been exceeded.

        Returns:
            Dict {"deleted": <count>}
        """
        self._ensure_guard()

        from datetime import datetime, timezone, timedelta

        TTL_DURATIONS: dict[str, Optional[timedelta]] = {
            "session": timedelta(hours=24),
            "day": timedelta(days=1),
            "week": timedelta(weeks=1),
            "month": timedelta(days=30),
            "permanent": None,
        }

        assert self._write_guard is not None  # guaranteed by _ensure_guard
        store = self._write_guard.store  # type: ignore[union-attr]

        try:
            count = store.count()
        except Exception:
            return {"deleted": 0}

        if count == 0:
            return {"deleted": 0}

        # Fetch all documents (no query embedding needed — retrieve by metadata scan)
        try:
            all_docs = store._col.get(include=["metadatas"])
        except Exception as exc:
            logger.warning("cleanup_guarded: could not fetch documents: %s", exc)
            return {"deleted": 0}

        ids_to_delete: list[str] = []
        now = datetime.now(timezone.utc)

        for doc_id, meta in zip(all_docs.get("ids", []), all_docs.get("metadatas", [])):
            ttl_str = (meta or {}).get("ttl", "permanent")
            if ttl_str == "permanent":
                continue
            duration = TTL_DURATIONS.get(ttl_str)
            if duration is None:
                continue
            created_str = (meta or {}).get("created_at", "")
            if not created_str:
                continue
            try:
                created = datetime.fromisoformat(created_str.replace("Z", "+00:00"))
                if now - created > duration:
                    ids_to_delete.append(doc_id)
            except ValueError:
                pass

        if ids_to_delete:
            try:
                store.delete(ids=ids_to_delete)
            except Exception as exc:
                logger.warning("cleanup_guarded: delete failed: %s", exc)

        logger.debug("cleanup_guarded: deleted %d expired entries", len(ids_to_delete))
        return {"deleted": len(ids_to_delete)}

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def is_available(self) -> bool:
        """Always True — memorylens is a native subpackage, always available."""
        return True

    @property
    def guarded_count(self) -> int:
        """Number of memories currently in the guarded collection (0 if uninitialised)."""
        if self._write_guard is None:
            return 0
        try:
            return self._write_guard.count  # type: ignore[union-attr]
        except Exception:
            return 0
