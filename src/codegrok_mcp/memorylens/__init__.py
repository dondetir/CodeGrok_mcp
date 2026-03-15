"""
codegrok_mcp.memorylens — Memory quality middleware (native).

Absorbed from the external memorylens package. Provides WriteGuard
interference detection for memory write operations.
"""

from .guard import WriteGuard
from .actions import ActionResult, MemoryObject
from .types import TemporalFact, Preference, Summary, EventLog, MemoryInput

__all__ = [
    "WriteGuard",
    "ActionResult",
    "MemoryObject",
    "TemporalFact",
    "Preference",
    "Summary",
    "EventLog",
    "MemoryInput",
]
