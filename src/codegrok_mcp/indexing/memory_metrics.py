"""
codegrok_mcp.indexing.memory_metrics
======================================
Lightweight telemetry for the MemoryLens write-guard pipeline.

Tracks every guarded write operation and surfaces summary statistics that can
be exposed via an MCP tool or admin endpoint.

Privacy guarantee
-----------------
Raw memory content is NEVER persisted.  Only a 16-hex-character SHA-256 prefix
(content_hash) is stored.  This is sufficient to detect exact duplicates in the
log but cannot be reversed to recover the original text.

Usage
-----
collector = MetricsCollector(persist_path="/tmp/memory_metrics.json")

# Record a write
collector.record_write(
    content="User prefers dark mode",
    action="COMMIT",
    score=0.12,
    interference_type="NO_INTERFERENCE",
    latency=87.3,
    affected_count=0,
    deleted_count=0,
)

# Query
summary = collector.get_summary()
recent  = collector.get_recent_interventions(n=3)
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


# ── WriteMetric dataclass ─────────────────────────────────────────────────────


@dataclass
class WriteMetric:
    """
    Immutable record of a single guarded write operation.

    Fields
    ------
    timestamp:          ISO-8601 UTC string of when the write was recorded.
    content_hash:       First 16 hex chars of SHA-256(content). Never full content.
    guard_action:       One of COMMIT | MERGE | SUPERSEDE | PARTITION.
    interference_score: Float [0, 1] — binary classifier probability from WriteGuard.
    interference_type:  6-class label from the type classifier, e.g. TEMPORAL_SUPERSESSION.
    latency_ms:         Wall-clock time for the full WriteGuard pipeline in milliseconds.
    affected_count:     Number of existing memories touched/modified by the action.
    deleted_count:      Number of existing memories deleted (only MERGE deletes; others 0).
    """

    timestamp: str
    content_hash: str           # sha256[:16] — privacy-safe fingerprint
    guard_action: str           # COMMIT | MERGE | SUPERSEDE | PARTITION
    interference_score: float   # [0.0, 1.0]
    interference_type: str      # 6-class label
    latency_ms: float           # pipeline wall-clock time
    affected_count: int         # number of existing memories touched
    deleted_count: int          # number of memories hard-deleted (MERGE only)

    @staticmethod
    def _hash_content(content: str) -> str:
        """Return the first 16 hex characters of SHA-256(content)."""
        return hashlib.sha256(content.encode("utf-8", errors="replace")).hexdigest()[:16]

    @classmethod
    def build(
        cls,
        content: str,
        action: str,
        score: float,
        interference_type: str,
        latency: float,
        affected: int,
        deleted: int,
    ) -> "WriteMetric":
        """Factory — hashes content immediately so the raw string never leaks."""
        return cls(
            timestamp=datetime.now(timezone.utc).isoformat(),
            content_hash=cls._hash_content(content),
            guard_action=action,
            interference_score=round(float(score), 6),
            interference_type=interference_type,
            latency_ms=round(float(latency), 3),
            affected_count=int(affected),
            deleted_count=int(deleted),
        )

    def to_dict(self) -> dict:
        return asdict(self)


# ── MetricsCollector ──────────────────────────────────────────────────────────


class MetricsCollector:
    """
    Append-only journal of WriteMetric records, persisted as a JSON file.

    Thread safety
    -------------
    Reads and writes are synchronous.  For concurrent MCP servers use a
    file-level lock or switch to an SQLite backend.  For MVP single-process
    usage the current implementation is safe.

    Args:
        persist_path: Absolute or relative path to the JSON metrics file.
                      The parent directory must exist.  The file is created
                      on the first record_write() call if it does not exist.
    """

    # Sentinel actions that represent write-guard interventions
    _INTERVENTION_ACTIONS: frozenset[str] = frozenset({"MERGE", "SUPERSEDE", "PARTITION"})

    def __init__(self, persist_path: str) -> None:
        self._path = Path(persist_path)
        self._records: list[WriteMetric] = []
        self._load()

    # ── Public API ────────────────────────────────────────────────────────────

    def record_write(
        self,
        content: str,
        action: str,
        score: float,
        interference_type: str,
        latency: float,
        affected: int,
        deleted: int,
    ) -> WriteMetric:
        """
        Append a new metric record and persist to disk.

        Args:
            content:           Raw memory content — hashed immediately, not stored.
            action:            Guard action string (COMMIT | MERGE | SUPERSEDE | PARTITION).
            score:             Interference probability from the binary classifier [0, 1].
            interference_type: 6-class type label from WriteGuard.
            latency:           Pipeline wall-clock time in milliseconds.
            affected:          Number of existing memories touched by the action.
            deleted:           Number of memories hard-deleted (MERGE only, else 0).

        Returns:
            The WriteMetric that was appended.
        """
        metric = WriteMetric.build(
            content=content,
            action=action,
            score=score,
            interference_type=interference_type,
            latency=latency,
            affected=affected,
            deleted=deleted,
        )
        self._records.append(metric)
        self._save()
        return metric

    def get_summary(self) -> dict:
        """
        Return aggregate statistics over all recorded writes.

        Returns
        -------
        dict with keys:
            total_writes:       int — total number of recorded write operations.
            interventions:      int — writes where action != COMMIT.
            avg_latency_ms:     float — mean pipeline latency across all writes.
            action_distribution: dict[str, int] — count per action label.
        """
        total = len(self._records)
        if total == 0:
            return {
                "total_writes": 0,
                "interventions": 0,
                "avg_latency_ms": 0.0,
                "action_distribution": {},
            }

        action_dist: dict[str, int] = {}
        intervention_count = 0
        total_latency = 0.0

        for rec in self._records:
            action_dist[rec.guard_action] = action_dist.get(rec.guard_action, 0) + 1
            if rec.guard_action in self._INTERVENTION_ACTIONS:
                intervention_count += 1
            total_latency += rec.latency_ms

        return {
            "total_writes": total,
            "interventions": intervention_count,
            "avg_latency_ms": round(total_latency / total, 3),
            "action_distribution": action_dist,
        }

    def get_recent_interventions(self, n: int = 3) -> list[dict]:
        """
        Return the last N write records where the action was NOT COMMIT.

        Interventions are writes where WriteGuard decided to MERGE, SUPERSEDE,
        or PARTITION rather than pass through.  These are the most interesting
        events for debugging interference behaviour.

        Args:
            n: Maximum number of intervention records to return.

        Returns:
            List of dicts (WriteMetric.to_dict()), most recent first.
        """
        interventions = [
            rec for rec in self._records
            if rec.guard_action in self._INTERVENTION_ACTIONS
        ]
        # Most recent first
        recent = interventions[-n:] if len(interventions) >= n else interventions
        return [r.to_dict() for r in reversed(recent)]

    def clear(self) -> None:
        """
        Wipe all in-memory records and delete the persisted file.

        Intended for tests only.  Not exposed via MCP.
        """
        self._records = []
        if self._path.exists():
            self._path.unlink()

    # ── Persistence ───────────────────────────────────────────────────────────

    def _load(self) -> None:
        """Load records from the JSON file (silently if the file does not exist)."""
        if not self._path.exists():
            return
        try:
            with self._path.open("r", encoding="utf-8") as fh:
                raw: list[dict] = json.load(fh)
            self._records = [
                WriteMetric(
                    timestamp=r["timestamp"],
                    content_hash=r["content_hash"],
                    guard_action=r["guard_action"],
                    interference_score=float(r["interference_score"]),
                    interference_type=r["interference_type"],
                    latency_ms=float(r["latency_ms"]),
                    affected_count=int(r["affected_count"]),
                    deleted_count=int(r["deleted_count"]),
                )
                for r in raw
            ]
            logger.debug(
                "MetricsCollector: loaded %d records from %s",
                len(self._records), self._path,
            )
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            logger.warning(
                "MetricsCollector: failed to load %s (%s). Starting fresh.",
                self._path, exc,
            )
            self._records = []

    def _save(self) -> None:
        """Persist all in-memory records to the JSON file atomically."""
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            payload = [r.to_dict() for r in self._records]
            # Write to a sibling tmp file first, then rename (atomic on POSIX)
            tmp_path = self._path.with_suffix(".tmp")
            with tmp_path.open("w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)
            tmp_path.replace(self._path)
        except OSError as exc:
            logger.error("MetricsCollector: failed to save %s: %s", self._path, exc)

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def record_count(self) -> int:
        """Total number of in-memory records."""
        return len(self._records)

    @property
    def persist_path(self) -> Path:
        """The Path object this collector is persisting to."""
        return self._path
