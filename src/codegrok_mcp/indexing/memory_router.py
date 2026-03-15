"""
MemoryRouter — routes remember/recall calls through raw MemoryRetriever
and optionally through MemoryLensAdapter for interference detection.

Design notes (from architect_decisions_codegrok.md):
- Raw MemoryRetriever is ALWAYS called (backward compat guarantee)
- WriteGuard pipeline runs in addition, never instead
- Metrics are recorded for every write/read regardless of enabled state
- All failures in the MemoryLens path are caught so raw path is unaffected
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, TYPE_CHECKING

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from codegrok_mcp.indexing.memory_retriever import MemoryRetriever
    from codegrok_mcp.indexing.memorylens_adapter import MemoryLensAdapter
    from codegrok_mcp.indexing.memory_metrics import MetricsCollector


class MemoryRouter:
    """
    Routes memory operations through the raw MemoryRetriever and optionally
    the MemoryLensAdapter for WriteGuard interference detection.

    The router is the single integration seam: all MCP server code that
    previously called state.memory_retriever directly should instead call
    state.memory_router when available.

    Backward compatibility contract:
    - If `enabled=False` or MemoryLens is unavailable, behaviour is identical
      to calling raw_retriever directly.
    - Return types from remember() and recall() match the raw retriever's
      return types so existing callers need no changes.
    """

    def __init__(
        self,
        raw_retriever: "MemoryRetriever",
        lens_adapter: "MemoryLensAdapter",
        metrics_collector: "MetricsCollector",
        enabled: bool = True,
    ) -> None:
        self._raw = raw_retriever
        self._adapter = lens_adapter
        self._metrics = metrics_collector
        self.enabled = enabled

    # ── Write ──────────────────────────────────────────────────────────────────

    def remember(
        self,
        content: str,
        memory_type: str,
        project: Optional[str] = None,
        tags: Optional[List[str]] = None,
        ttl: str = "permanent",
        source: str = "user",
        related_to: Optional[List[str]] = None,
        supersedes: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        """
        Store a memory.

        Always writes to the raw "memories" collection via MemoryRetriever.
        When enabled, also pipes through WriteGuard (MemoryLensAdapter) and
        annotates the raw memory's metadata with the guard action.

        Returns:
            Memory object from raw_retriever.remember() — identical to what
            callers received before the router existed.
        """
        t0 = time.perf_counter()
        guard_action: str = "SKIPPED"
        guard_score: float = 0.0
        guard_type: str = "NO_INTERFERENCE"
        guard_latency_ms: float = 0.0
        guard_success: bool = False

        # --- MemoryLens path (optional, non-blocking) -------------------------
        lens_meta: Dict[str, Any] = {}
        if self.enabled:
            try:
                lens_t0 = time.perf_counter()
                action_result = self._adapter.write_guarded(
                    content=content,
                    metadata={
                        "memory_type": memory_type,
                        "tags": ",".join(tags or []),
                        "ttl": ttl,
                        "source": source,
                        "related_to": ",".join(related_to or []),
                        "supersedes": supersedes or "",
                        **(metadata or {}),
                    },
                )
                guard_latency_ms = (time.perf_counter() - lens_t0) * 1000
                guard_action = action_result.action
                guard_score = action_result.interference_score
                guard_type = action_result.interference_type
                guard_success = action_result.success
                lens_meta = {
                    "guard_action": guard_action,
                    "guard_interference_score": guard_score,
                    "guard_interference_type": guard_type,
                }
            except Exception as e:
                # MemoryLens failure must never break the raw write path
                logger.debug("MemoryLens write_guarded failed: %s", e)

        # --- Raw path (ALWAYS) ------------------------------------------------
        merged_metadata = {**(metadata or {}), **lens_meta}
        memory = self._raw.remember(
            content=content,
            memory_type=memory_type,
            tags=tags,
            ttl=ttl,
            source=source,
            related_to=related_to,
            supersedes=supersedes,
            metadata=merged_metadata,
        )

        total_latency_ms = (time.perf_counter() - t0) * 1000

        # --- Record metrics ---------------------------------------------------
        try:
            self._metrics.record_write(
                content=content,
                action=guard_action,
                score=guard_score,
                interference_type=guard_type,
                latency=guard_latency_ms,
                affected=0,
                deleted=0,
            )
        except Exception as e:
            logger.debug("MemoryLens metrics record_write failed: %s", e)

        return memory

    # ── Internal helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _normalize_guarded_results(guarded_raw: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Convert retrieve_guarded() output to raw recall format.

        retrieve_guarded() returns: {id, text, metadata, distance}
        raw recall returns:         {id, content, memory_type, tags, created_at,
                                     relevance, source, related_to, supersedes}

        Normalising here keeps the router's public contract stable regardless
        of which underlying collection produced the results.
        """
        normalized: List[Dict[str, Any]] = []
        for g in guarded_raw:
            dist = g.get("distance") or 0.0
            relevance = round(1.0 / (1.0 + dist), 3)
            meta = g.get("metadata") or {}
            normalized.append({
                "id": g.get("id", ""),
                "content": g.get("text", ""),
                "memory_type": meta.get("memory_type", "unknown"),
                "tags": [t for t in meta.get("tags", "").split(",") if t],
                "created_at": meta.get("created_at"),
                "relevance": relevance,
                "source": meta.get("source", "unknown"),
                "related_to": [r for r in meta.get("related_to", "").split(",") if r],
                "supersedes": meta.get("supersedes") or None,
            })
        return normalized

    # ── Read ───────────────────────────────────────────────────────────────────

    def recall(
        self,
        query: str,
        source: str = "auto",
        n_results: int = 5,
        **kwargs,
    ):
        """
        Retrieve memories using semantic search.

        Args:
            query:     Natural language search query.
            source:    Routing selector:
                         "auto"     → guarded if enabled, else raw
                         "raw"      → raw_retriever.recall() only
                         "guarded"  → lens_adapter.retrieve_guarded() only
                         "compare"  → dict with both "raw" and "guarded" results
            n_results: Number of results.
            **kwargs:  Forwarded to the underlying retriever(s) as-is.

        Returns:
            Depends on `source`:
            - "raw" / "auto" (disabled): List[dict] from raw retriever
            - "guarded" / "auto" (enabled): List[dict] from guarded retriever
            - "compare": {"raw": List[dict], "guarded": List[dict]}
        """
        if source == "raw":
            return self._raw.recall(query=query, n_results=n_results, **kwargs)

        if source == "guarded":
            if not self.enabled:
                # Graceful degradation: caller asked for guarded but it's off
                return self._raw.recall(query=query, n_results=n_results, **kwargs)
            try:
                raw_guarded = self._adapter.retrieve_guarded(
                    query=query, top_k=n_results
                )
                return self._normalize_guarded_results(raw_guarded)
            except Exception as e:
                logger.debug("MemoryLens retrieve_guarded (guarded) failed: %s", e)
                return self._raw.recall(query=query, n_results=n_results, **kwargs)

        if source == "compare":
            raw_results = self._raw.recall(
                query=query, n_results=n_results, **kwargs
            )
            guarded_results: List[Dict[str, Any]] = []
            if self.enabled:
                try:
                    raw_guarded = self._adapter.retrieve_guarded(
                        query=query, top_k=n_results
                    )
                    guarded_results = self._normalize_guarded_results(raw_guarded)
                except Exception as e:
                    logger.debug("MemoryLens retrieve_guarded (compare) failed: %s", e)
            return {"raw": raw_results, "guarded": guarded_results}

        # source == "auto" (default)
        if self.enabled:
            try:
                raw_guarded = self._adapter.retrieve_guarded(
                    query=query, top_k=n_results
                )
                return self._normalize_guarded_results(raw_guarded)
            except Exception as e:
                logger.debug("MemoryLens retrieve_guarded (auto) failed: %s", e)
        return self._raw.recall(query=query, n_results=n_results, **kwargs)

    # ── Control ────────────────────────────────────────────────────────────────

    def toggle(self, enabled: bool) -> None:
        """Enable or disable the MemoryLens path at runtime."""
        self.enabled = enabled

    # ── Stats ──────────────────────────────────────────────────────────────────

    def get_stats(self) -> Dict[str, Any]:
        """
        Return combined metrics summary and store sizes.

        Returns a dict with:
        - memorylens_enabled: bool
        - raw_store_count: int
        - guarded_store_count: int (0 if unavailable)
        - metrics_summary: dict from MetricsCollector.summary()
        """
        raw_count: int = 0
        guarded_count: int = 0

        try:
            raw_count = self._raw.collection.count()
        except Exception:
            pass

        if self.enabled:
            try:
                guarded_count = self._adapter.guarded_count
            except Exception:
                pass

        metrics_summary: Dict[str, Any] = {}
        try:
            metrics_summary = self._metrics.get_summary()
        except Exception:
            pass

        return {
            "memorylens_enabled": self.enabled,
            "raw_store_count": raw_count,
            "guarded_store_count": guarded_count,
            "metrics_summary": metrics_summary,
        }
