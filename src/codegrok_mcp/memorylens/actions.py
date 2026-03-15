"""
memorylens.actions
==================
Ported and refactored from idea-a-write-guard/src/actions.py.

Four preemptive write actions:
  MERGE      — NEAR_DUPLICATE: consolidate two paraphrase memories into one
  SUPERSEDE  — TEMPORAL_SUPERSESSION: mark old memory superseded, create version chain
  PARTITION  — SEMANTIC_OVERLAP / CONTRADICTORY: add disambiguating context metadata
  COMMIT     — NO_INTERFERENCE / FAN_EFFECT: write proceeds normally

Public API:
    from codegrok_mcp.memorylens.actions import dispatch_action, MemoryObject, ActionResult
"""

from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Optional


# ─── Data structures ──────────────────────────────────────────────────────────

@dataclass
class MemoryObject:
    """A single unit of stored memory."""
    memory_id: str
    text: str
    created_at: str
    metadata: dict = field(default_factory=dict)

    @staticmethod
    def new(text: str, metadata: dict | None = None) -> "MemoryObject":
        return MemoryObject(
            memory_id=str(uuid.uuid4()),
            text=text,
            created_at=datetime.now(timezone.utc).isoformat(),
            metadata=metadata or {},
        )

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ActionResult:
    """Result returned by WriteGuard.write()."""
    action: str                    # MERGE | SUPERSEDE | PARTITION | COMMIT
    success: bool
    written_memories: list         # MemoryObjects written to the store
    deleted_memory_ids: list       # IDs removed from the store
    affected: list = field(default_factory=list)  # IDs of all affected existing memories
    interference_score: float = 0.0               # binary_prob from classifier
    interference_type: str = "NO_INTERFERENCE"    # 6-class type label
    metadata: dict = field(default_factory=dict)
    latency_ms: float = 0.0
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


# ─── Context-tag inference (for PARTITION) ────────────────────────────────────

def _infer_context_tags(text: str) -> dict:
    text_lower = text.lower()
    tags: dict = {}

    temporal_keywords = [
        "yesterday", "last night", "last week", "recently", "today",
        "this morning", "this week", "just", "earlier", "tonight",
    ]
    date_pattern = (
        r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
        r"january|february|march|april|may|june|july|august|"
        r"september|october|november|december|\d{4})\b"
    )
    has_temporal = any(kw in text_lower for kw in temporal_keywords)
    has_date = bool(re.search(date_pattern, text_lower))

    if has_temporal or has_date:
        tags["context_type"] = "specific_event"
        for kw in temporal_keywords:
            if kw in text_lower:
                tags["time_reference"] = kw
                break
    else:
        tags["context_type"] = "general_preference"

    scope_keywords = {
        "at work": "professional", "at the office": "professional",
        "for work": "professional", "professionally": "professional",
        "at home": "personal", "personally": "personal",
        "on weekends": "leisure", "for fun": "leisure",
        "competitively": "competitive",
    }
    for kw, scope in scope_keywords.items():
        if kw in text_lower:
            tags["scope"] = scope
            break

    if any(w in text_lower for w in ["loves", "enjoys", "prefers", "likes", "is a fan", "interested in"]):
        tags["statement_type"] = "preference"
    elif any(w in text_lower for w in ["had", "ordered", "went", "visited", "watched", "read"]):
        tags["statement_type"] = "event"
    elif any(w in text_lower for w in ["is", "works", "drives", "lives", "has", "knows", "specializes"]):
        tags["statement_type"] = "fact"
    else:
        tags["statement_type"] = "general"

    return tags


# ─── Individual action implementations ───────────────────────────────────────

def execute_merge(
    memory_a: MemoryObject,
    memory_b: MemoryObject,
    store,
    llm=None,
) -> ActionResult:
    """
    MERGE: consolidate two near-duplicate memories into one.

    Args:
        memory_a:  Existing memory in store.
        memory_b:  Incoming memory.
        store:     MemoryStore-compatible object.
        llm:       Optional LLM adapter (uses ollama_merge if provided, else rule-based).
    """
    t0 = time.perf_counter()

    if llm is not None:
        try:
            merged_text = llm.merge(memory_a.text, memory_b.text)
        except Exception:
            merged_text = _rule_merge(memory_a.text, memory_b.text)
    else:
        merged_text = _rule_merge(memory_a.text, memory_b.text)

    merged_memory = MemoryObject.new(
        text=merged_text,
        metadata={
            "action": "MERGE",
            "merged_from": [memory_a.memory_id, memory_b.memory_id],
            "original_a": memory_a.text,
            "original_b": memory_b.text,
        },
    )

    try:
        store.delete(ids=[memory_a.memory_id])
    except Exception:
        pass

    store.add(
        documents=[merged_memory.text],
        ids=[merged_memory.memory_id],
        metadatas=[merged_memory.metadata],
    )

    return ActionResult(
        action="MERGE",
        success=True,
        written_memories=[merged_memory],
        deleted_memory_ids=[memory_a.memory_id],
        affected=[memory_a.memory_id],
        metadata={
            "merged_text": merged_text,
            "original_a": memory_a.text,
            "original_b": memory_b.text,
            "used_llm": llm is not None,
        },
        latency_ms=(time.perf_counter() - t0) * 1000,
        notes="Merged near-duplicate into consolidated memory.",
    )


def _rule_merge(text_a: str, text_b: str) -> str:
    """Rule-based fallback: prefer the longer, more informative version."""
    if len(text_b) >= len(text_a):
        return text_b
    return text_a


def execute_supersede(
    memory_a: MemoryObject,
    memory_b: MemoryObject,
    store,
) -> ActionResult:
    """
    SUPERSEDE: temporal version chain — old memory archived, new memory active.
    """
    t0 = time.perf_counter()
    now_iso = datetime.now(timezone.utc).isoformat()

    updated_a_metadata = {
        **memory_a.metadata,
        "action": "SUPERSEDE",
        "active": False,
        "superseded_by": memory_b.memory_id,
        "valid_until": now_iso,
    }
    memory_b_metadata = {
        **memory_b.metadata,
        "action": "SUPERSEDE",
        "active": True,
        "supersedes": memory_a.memory_id,
        "valid_from": now_iso,
        "previous_text": memory_a.text,
    }

    try:
        store.update(ids=[memory_a.memory_id], metadatas=[updated_a_metadata])
    except Exception:
        store.add(
            documents=[memory_a.text],
            ids=[memory_a.memory_id],
            metadatas=[updated_a_metadata],
        )

    new_memory = MemoryObject(
        memory_id=memory_b.memory_id,
        text=memory_b.text,
        created_at=now_iso,
        metadata=memory_b_metadata,
    )
    store.add(
        documents=[new_memory.text],
        ids=[new_memory.memory_id],
        metadatas=[new_memory.metadata],
    )

    chain_valid = (
        updated_a_metadata.get("superseded_by") == memory_b.memory_id
        and memory_b_metadata.get("supersedes") == memory_a.memory_id
        and updated_a_metadata.get("active") is False
        and memory_b_metadata.get("active") is True
    )

    return ActionResult(
        action="SUPERSEDE",
        success=chain_valid,
        written_memories=[new_memory],
        deleted_memory_ids=[],
        affected=[memory_a.memory_id],
        metadata={
            "chain_valid": chain_valid,
            "old_memory_id": memory_a.memory_id,
            "new_memory_id": memory_b.memory_id,
            "old_text": memory_a.text,
            "new_text": memory_b.text,
        },
        latency_ms=(time.perf_counter() - t0) * 1000,
        notes="Old memory archived with superseded_by; new memory active.",
    )


def execute_partition(
    memory_a: MemoryObject,
    memory_b: MemoryObject,
    store,
) -> ActionResult:
    """
    PARTITION: both memories retained with disambiguating context metadata.
    """
    t0 = time.perf_counter()
    partition_group = str(uuid.uuid4())
    now_iso = datetime.now(timezone.utc).isoformat()

    tags_a = _infer_context_tags(memory_a.text)
    tags_b = _infer_context_tags(memory_b.text)

    if tags_a.get("context_type") == tags_b.get("context_type") == "specific_event":
        tags_a["context_type"] = "specific_event_prior"
        tags_b["context_type"] = "specific_event_new"
    elif tags_a.get("context_type") == tags_b.get("context_type") == "general_preference":
        tags_a["source_position"] = "existing"
        tags_b["source_position"] = "incoming"

    updated_a_metadata = {
        **memory_a.metadata,
        "action": "PARTITION",
        "partition_group": partition_group,
        "partition_role": "A",
        "partition_updated_at": now_iso,
        **{f"ctx_{k}": v for k, v in tags_a.items()},
    }
    memory_b_metadata = {
        **memory_b.metadata,
        "action": "PARTITION",
        "partition_group": partition_group,
        "partition_role": "B",
        "partition_created_at": now_iso,
        **{f"ctx_{k}": v for k, v in tags_b.items()},
    }

    try:
        store.update(ids=[memory_a.memory_id], metadatas=[updated_a_metadata])
    except Exception:
        store.add(
            documents=[memory_a.text],
            ids=[memory_a.memory_id],
            metadatas=[updated_a_metadata],
        )

    new_memory_b = MemoryObject(
        memory_id=memory_b.memory_id,
        text=memory_b.text,
        created_at=now_iso,
        metadata=memory_b_metadata,
    )
    store.add(
        documents=[new_memory_b.text],
        ids=[new_memory_b.memory_id],
        metadatas=[new_memory_b.metadata],
    )

    updated_a = MemoryObject(
        memory_id=memory_a.memory_id,
        text=memory_a.text,
        created_at=memory_a.created_at,
        metadata=updated_a_metadata,
    )

    return ActionResult(
        action="PARTITION",
        success=True,
        written_memories=[updated_a, new_memory_b],
        deleted_memory_ids=[],
        affected=[memory_a.memory_id],
        metadata={
            "partition_group": partition_group,
            "tags_a": tags_a,
            "tags_b": tags_b,
        },
        latency_ms=(time.perf_counter() - t0) * 1000,
        notes="Both memories retained with disambiguating context metadata.",
    )


def execute_commit(
    memory_b: MemoryObject,
    store,
) -> ActionResult:
    """
    COMMIT: no interference detected — write memory_b as-is.
    """
    t0 = time.perf_counter()
    now_iso = datetime.now(timezone.utc).isoformat()

    memory_b_metadata = {
        **memory_b.metadata,
        "action": "COMMIT",
        "committed_at": now_iso,
    }
    memory_b_final = MemoryObject(
        memory_id=memory_b.memory_id,
        text=memory_b.text,
        created_at=now_iso,
        metadata=memory_b_metadata,
    )
    store.add(
        documents=[memory_b_final.text],
        ids=[memory_b_final.memory_id],
        metadatas=[memory_b_final.metadata],
    )

    return ActionResult(
        action="COMMIT",
        success=True,
        written_memories=[memory_b_final],
        deleted_memory_ids=[],
        affected=[],
        latency_ms=(time.perf_counter() - t0) * 1000,
        notes="No interference detected; memory written as-is.",
    )


# ─── Action dispatcher ────────────────────────────────────────────────────────

def dispatch_action(
    action: str,
    memory_a: Optional[MemoryObject],
    memory_b: MemoryObject,
    store,
    llm=None,
) -> ActionResult:
    """
    Route to the correct action executor.

    Args:
        action:   MERGE | SUPERSEDE | PARTITION | COMMIT
        memory_a: Existing memory (None → always falls back to COMMIT)
        memory_b: Incoming memory
        store:    MemoryStore-compatible object
        llm:      Optional LLM adapter (used by MERGE)
    """
    if action == "COMMIT" or memory_a is None:
        return execute_commit(memory_b=memory_b, store=store)
    if action == "MERGE":
        return execute_merge(memory_a=memory_a, memory_b=memory_b, store=store, llm=llm)
    if action == "SUPERSEDE":
        return execute_supersede(memory_a=memory_a, memory_b=memory_b, store=store)
    if action == "PARTITION":
        return execute_partition(memory_a=memory_a, memory_b=memory_b, store=store)
    raise ValueError(f"Unknown action: {action!r}. Must be one of MERGE, SUPERSEDE, PARTITION, COMMIT")
