"""
memorylens.types
=================
Typed memory objects from Idea B (CFRMT — Commutative, idempotent, associative merge semantics).

These types carry semantic metadata that allows the merge system to apply
the correct merge strategy per type:
  - TemporalFact:  facts that change over time (supersession semantics)
  - Preference:    user preferences (commutative merge)
  - Summary:       compression artifacts (idempotent merge)
  - EventLog:      immutable append-only events

All types are plain dataclasses. Use them in place of raw strings when you
want typed merge semantics. Plain strings are also accepted everywhere.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class TemporalFact:
    """
    A fact that may change over time.
    Merge strategy: SUPERSEDE (newer replaces older, old is archived).

    Example:
        TemporalFact(text="User lives in Austin", valid_from="2024-01-01")
    """
    text: str
    valid_from: str = field(default_factory=_now)
    valid_until: Optional[str] = None
    active: bool = True
    source: Optional[str] = None
    metadata: dict = field(default_factory=dict)

    def to_text(self) -> str:
        return self.text

    @property
    def memory_type(self) -> str:
        return "TemporalFact"


@dataclass
class Preference:
    """
    A user preference, taste, or recurring pattern.
    Merge strategy: MERGE (commutative — order doesn't matter).

    Example:
        Preference(text="User prefers dark mode", topic="UI")
    """
    text: str
    topic: Optional[str] = None
    confidence: float = 1.0
    source: Optional[str] = None
    metadata: dict = field(default_factory=dict)

    def to_text(self) -> str:
        return self.text

    @property
    def memory_type(self) -> str:
        return "Preference"


@dataclass
class Summary:
    """
    A compressed summary of a longer interaction or document.
    Merge strategy: idempotent merge (merge(S, S) == S).

    Example:
        Summary(text="User discussed Python async patterns for 2 hours")
    """
    text: str
    source_span: Optional[str] = None   # e.g. "session_2024-01-01"
    compression_ratio: Optional[float] = None
    metadata: dict = field(default_factory=dict)

    def to_text(self) -> str:
        return self.text

    @property
    def memory_type(self) -> str:
        return "Summary"


@dataclass
class EventLog:
    """
    An immutable, append-only event record.
    Merge strategy: COMMIT (events are never overwritten).

    Example:
        EventLog(text="User completed onboarding", event_type="milestone")
    """
    text: str
    event_type: Optional[str] = None
    occurred_at: str = field(default_factory=_now)
    metadata: dict = field(default_factory=dict)

    def to_text(self) -> str:
        return self.text

    @property
    def memory_type(self) -> str:
        return "EventLog"


# Union type for anything accepted as memory input
MemoryInput = str | TemporalFact | Preference | Summary | EventLog


def extract_text(memory: MemoryInput) -> str:
    """Extract plain text from any MemoryInput type."""
    if isinstance(memory, str):
        return memory
    return memory.to_text()


def extract_metadata(memory: MemoryInput) -> dict:
    """Extract metadata dict from a typed memory (empty dict for plain strings)."""
    if isinstance(memory, str):
        return {}
    base = dict(memory.metadata)
    base["memory_type"] = memory.memory_type
    return base
