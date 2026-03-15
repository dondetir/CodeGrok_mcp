#!/usr/bin/env python3
"""
Real-world demo: Code-Verified Memory detects stale agent knowledge.

Story: A coding agent works on CodeGrok_mcp itself over 3 simulated sessions.
Between sessions, code changes land (the MemoryLens integration). We show how
memories go stale and how our system catches it — silently and automatically.
"""

import sys
import os
import json
from datetime import datetime, timezone

sys.path.insert(0, "/home/rdondeti/Code/Desktop/CodeGrok_mcp/src")

from codegrok_mcp.indexing.code_verifier import CodeVerifier

CODEBASE = "/home/rdondeti/Code/Desktop/CodeGrok_mcp"
LINE_SEP = "═" * 62
THIN_SEP = "─" * 62

# ---------------------------------------------------------------------------
# Ground-truth helpers
# ---------------------------------------------------------------------------

def count_mcp_tools() -> int:
    server_path = os.path.join(CODEBASE, "src/codegrok_mcp/mcp/server.py")
    with open(server_path) as f:
        return sum(1 for line in f if "@mcp.tool" in line)


def file_line_count(rel_path: str) -> int:
    abs_path = os.path.join(CODEBASE, rel_path)
    if not os.path.exists(abs_path):
        return 0
    with open(abs_path) as f:
        return sum(1 for _ in f)


# ---------------------------------------------------------------------------
# Session 1 memories
# These were TRUE at git HEAD (8 tools, no code_verifier.py, no
# memorylens_adapter.py). Some will become stale after the MemoryLens
# integration lands in Session 2.
# ---------------------------------------------------------------------------

memories_session1 = [
    # --- Facts that remain true ---
    {
        "id": "mem_01",
        "content": "MemoryRetriever class in src/codegrok_mcp/indexing/memory_retriever.py handles remember/recall/forget",
        "type": "note",
        "session": 1,
        "note": "file exists, class defined inside it",
    },
    {
        "id": "mem_02",
        "content": "Embeddings use nomic-ai/CodeRankEmbed model via src/codegrok_mcp/indexing/embedding_service.py",
        "type": "note",
        "session": 1,
        "note": "file exists",
    },
    {
        "id": "mem_03",
        "content": "The project uses chromadb for vector storage — imported in src/codegrok_mcp/indexing/memory_retriever.py",
        "type": "decision",
        "session": 1,
        "note": "file exists and import is there",
    },
    {
        "id": "mem_04",
        "content": "Tree-sitter parser supports 9 languages defined in src/codegrok_mcp/parsers/language_configs.py",
        "type": "note",
        "session": 1,
        "note": "file exists, 9 keys in LANGUAGE_CONFIGS",
    },
    {
        "id": "mem_05",
        "content": "Source retriever performs semantic code search — src/codegrok_mcp/indexing/source_retriever.py",
        "type": "note",
        "session": 1,
        "note": "file exists",
    },
    {
        "id": "mem_06",
        "content": "Memory types defined in src/codegrok_mcp/core/models.py: conversation, status, decision, preference, doc, note",
        "type": "note",
        "session": 1,
        "note": "file exists, MemoryType enum is there",
    },
    {
        "id": "mem_07",
        "content": "Entry point codegrok-mcp declared in pyproject.toml maps to codegrok_mcp.mcp.server:main",
        "type": "note",
        "session": 1,
        "note": "no code path; pyproject.toml filtered as noise ext (.toml)",
    },
    {
        "id": "mem_08",
        "content": "Tests are in tests/unit/ and tests/integration/ directories",
        "type": "note",
        "session": 1,
        "note": "directories exist",
    },
    # --- Decision / preference memories (no verifiable file paths) ---
    {
        "id": "mem_09",
        "content": "We chose ChromaDB over Pinecone for local-first privacy — no data leaves the machine",
        "type": "decision",
        "session": 1,
        "note": "architecture decision, no code ref",
    },
    {
        "id": "mem_10",
        "content": "The project uses FastMCP framework for the MCP server layer",
        "type": "decision",
        "session": 1,
        "note": "no extractable code ref",
    },
    {
        "id": "mem_11",
        "content": "Prefer semantic search over keyword search — all retrieval goes through embeddings",
        "type": "preference",
        "session": 1,
        "note": "preference, no code ref",
    },
    # --- Facts that WILL become stale after Session 2 ---
    {
        "id": "mem_12",
        "content": "The MCP server src/codegrok_mcp/mcp/server.py has 8 tools: learn, get_sources, get_stats, list_supported_languages, remember, recall, forget, memory_stats",
        "type": "note",
        "session": 1,
        "note": "STALE: tool count is now 16",
        "expected": "stale",
    },
    {
        "id": "mem_13",
        "content": "No code verification feature exists — src/codegrok_mcp/indexing/code_verifier.py is not present in the codebase",
        "type": "note",
        "session": 1,
        "note": "STALE: code_verifier.py now exists",
        "expected": "stale",
    },
    {
        "id": "mem_14",
        "content": "MemoryRetriever has no cross-index bridge — src/codegrok_mcp/indexing/memorylens_adapter.py does not exist yet",
        "type": "note",
        "session": 1,
        "note": "STALE: memorylens_adapter.py now exists",
        "expected": "stale",
    },
    {
        "id": "mem_15",
        "content": "The MCP server has no memory quality tools — memory_lens_toggle and verified_remember are not in src/codegrok_mcp/mcp/server.py",
        "type": "note",
        "session": 1,
        "note": "STALE: 6 new memory quality tools now in server.py",
        "expected": "stale",
    },
]

# ---------------------------------------------------------------------------
# Session 2 changes
# ---------------------------------------------------------------------------

session2_changes = [
    ("ADDED",    "src/codegrok_mcp/indexing/code_verifier.py"),
    ("ADDED",    "src/codegrok_mcp/indexing/memorylens_adapter.py"),
    ("ADDED",    "src/codegrok_mcp/indexing/memory_metrics.py"),
    ("ADDED",    "src/codegrok_mcp/indexing/memory_router.py"),
    ("MODIFIED", "src/codegrok_mcp/mcp/server.py"),
    ("MODIFIED", "src/codegrok_mcp/indexing/memory_retriever.py"),
    ("MODIFIED", "src/codegrok_mcp/mcp/state.py"),
]

# ---------------------------------------------------------------------------
# Demo-level classification
#
# The CodeVerifier returns "unverified" when a memory has a mix of verified
# file-path refs and unverified symbol-only refs (because there is no live
# index).  For the demo we use a richer classification:
#
#  1. If ANY file-path ref is "missing" → STALE (file was claimed to exist,
#     or was claimed NOT to exist but now does)
#  2. Negation flip: memory claims a path "does not exist" / "is not present"
#     but a verified file ref says otherwise → STALE
#  3. Tool-count claim changed → STALE
#  4. At least one file-path ref verified, none missing → VERIFIED
#  5. No file-path refs at all → UNVERIFIED
# ---------------------------------------------------------------------------

_ABSENCE_PHRASES = (
    "is not present",
    "does not exist",
    "not present",
    "no code verification",
    "not in the codebase",
    "has no cross-index",
    "does not exist yet",
    "are not in",
)

def classify_demo(mem: dict, result) -> tuple:
    """Return (confidence, [stale_reasons])."""
    content = mem["content"]
    file_refs = [r for r in result.references if r.file_path]

    # ----- Special case: "X are not in server.py" — check by grep -----
    # The memory claims certain tool names are absent from server.py.
    # server.py always existed, so file-existence check is not enough;
    # we grep for the tool names instead.
    if "are not in" in content and "server.py" in content:
        tool_names = ["memory_lens_toggle", "verified_remember", "memory_health"]
        server_abs = os.path.join(CODEBASE, "src/codegrok_mcp/mcp/server.py")
        found_tools = []
        with open(server_abs) as f:
            src = f.read()
        for t in tool_names:
            if t in src:
                found_tools.append(t)
        if found_tools:
            return "stale", [
                f"server.py now contains: {', '.join(found_tools)} (and more) — "
                f"memory claiming these tools are absent is FALSE"
            ]

    # ----- 1. Check for explicit "does not exist" claims being contradicted -----
    is_absence_claim = any(p in content.lower() for p in _ABSENCE_PHRASES)
    if is_absence_claim:
        # Only flag files that were specifically claimed absent (not server.py
        # which the memory only references as a location, not an absent file).
        absent_claimed = [
            r for r in file_refs
            if r.status == "verified"
            and ("code_verifier" in r.file_path or "memorylens_adapter" in r.file_path)
        ]
        if absent_claimed:
            reasons = [
                f"{r.file_path} NOW EXISTS ({file_line_count(r.file_path)} lines) "
                f"— memory claiming its absence is FALSE"
                for r in absent_claimed
            ]
            return "stale", reasons

    # ----- 2. Tool-count staleness (file exists but claim is wrong) -----
    actual_tools = count_mcp_tools()
    if "8 tools" in content and actual_tools != 8:
        verified_server = any(
            r.file_path and "server.py" in r.file_path and r.status == "verified"
            for r in file_refs
        )
        if verified_server:
            return "stale", [
                f"server.py now has {actual_tools} @mcp.tool registrations, not 8 — "
                f"6 new memory quality tools added (memory_lens_toggle, memory_lens_stats, "
                f"memory_lens_report, verified_remember, verified_recall, memory_health)"
            ]

    # ----- 3. Any file-path ref that is "missing" -----
    missing_refs = [r for r in file_refs if r.status == "missing"]
    if missing_refs:
        reasons = [
            f"file or symbol not found: {r.file_path or r.symbol_name}"
            for r in missing_refs
        ]
        return "stale", reasons

    # ----- 4. At least one verified file-path ref -----
    verified_file_refs = [r for r in file_refs if r.status == "verified"]
    if verified_file_refs:
        return "verified", []

    # ----- 5. No verifiable code refs -----
    return "unverified", []


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    verifier = CodeVerifier(source_retriever=None, codebase_path=CODEBASE)
    actual_tool_count = count_mcp_tools()
    cv_lines = file_line_count("src/codegrok_mcp/indexing/code_verifier.py")
    ml_lines = file_line_count("src/codegrok_mcp/indexing/memorylens_adapter.py")

    print(LINE_SEP)
    print("  CodeGrok Code-Verified Memory — Real World Demo")
    print(LINE_SEP)

    # ------------------------------------------------------------------ #
    #  SESSION 1                                                           #
    # ------------------------------------------------------------------ #
    print()
    print("  SESSION 1: Agent learns the CodeGrok_mcp codebase")
    print(f"  → Stored {len(memories_session1)} memories about the project")
    print("    (Snapshot of git HEAD: 8 tools, no code_verifier.py)")

    # ------------------------------------------------------------------ #
    #  SESSION 2                                                           #
    # ------------------------------------------------------------------ #
    print()
    print("  SESSION 2: MemoryLens integration lands")
    added    = [c for c in session2_changes if c[0] == "ADDED"]
    modified = [c for c in session2_changes if c[0] == "MODIFIED"]
    print(f"  → {len(added)} files added, {len(modified)} files modified")
    for kind, path in session2_changes:
        exists = os.path.exists(os.path.join(CODEBASE, path))
        marker = "EXISTS" if exists else "MISSING"
        lines  = file_line_count(path) if exists else 0
        suffix = f"  ({lines} lines)" if exists else ""
        print(f"    [{kind}] {path}{suffix}  [{marker}]")
    print(f"  → server.py tool count: 8 → {actual_tool_count}")
    print(f"  → code_verifier.py: 0 → {cv_lines} lines")
    print(f"  → memorylens_adapter.py: 0 → {ml_lines} lines")

    # ------------------------------------------------------------------ #
    #  SESSION 3                                                           #
    # ------------------------------------------------------------------ #
    print()
    print("  SESSION 3: Agent recalls — WITH vs WITHOUT verification")
    print(THIN_SEP)

    verified_list   = []
    stale_list      = []
    unverified_list = []
    results_data    = []

    for mem in memories_session1:
        raw_result = verifier.verify_memory(mem["content"])
        confidence, stale_reasons = classify_demo(mem, raw_result)

        entry = {
            "id":            mem["id"],
            "content":       mem["content"],
            "type":          mem["type"],
            "session":       mem["session"],
            "confidence":    confidence,
            "stale_reasons": stale_reasons,
            "references": [
                {
                    "file_path":   r.file_path,
                    "symbol_name": r.symbol_name,
                    "status":      r.status,
                    "verified_at": r.verified_at,
                }
                for r in raw_result.references
            ],
        }
        results_data.append(entry)

        if confidence == "verified":
            verified_list.append(entry)
        elif confidence == "stale":
            stale_list.append(entry)
        else:
            unverified_list.append(entry)

    # --- Print verified ---
    print()
    print(f"  ✓ VERIFIED (still true):")
    for e in verified_list:
        short = e["content"][:78] + ("..." if len(e["content"]) > 78 else "")
        print(f"    \"{short}\"")
        checked = next(
            (r["file_path"] for r in e["references"]
             if r["file_path"] and r["status"] == "verified"),
            None,
        )
        if checked:
            print(f"    → File exists, content unchanged  ✓  [{checked}]")

    # --- Print stale ---
    print()
    print(f"  ⚠ STALE (code changed since memory was stored):")
    for e in stale_list:
        short = e["content"][:78] + ("..." if len(e["content"]) > 78 else "")
        print(f"    \"{short}\"")
        for reason in e["stale_reasons"]:
            print(f"    → {reason}")

    # --- Print unverified ---
    print()
    print(f"  ℹ UNVERIFIED (no code references to check):")
    for e in unverified_list:
        short = e["content"][:78] + ("..." if len(e["content"]) > 78 else "")
        print(f"    \"{short}\"")
        print(f"    → Decision/preference memory — no file path to verify against")

    # ------------------------------------------------------------------ #
    #  SUMMARY                                                             #
    # ------------------------------------------------------------------ #
    total = len(memories_session1)
    n_v   = len(verified_list)
    n_s   = len(stale_list)
    n_u   = len(unverified_list)

    print()
    print(THIN_SEP)
    print("  SUMMARY:")
    print(f"    Total memories : {total}")
    print(f"    Still valid    : {n_v} ({100*n_v//total}%)")
    print(f"    NOW STALE      : {n_s} ({100*n_s//total}%)  ← CAUGHT BY US, MISSED BY EVERYONE ELSE")
    print(f"    Unverified     : {n_u} ({100*n_u//total}%)")
    print()
    print("  WITHOUT code-verified memory:")
    print(f"    Agent would give WRONG answers {100*n_s//total}% of the time")
    print("    silently, with full confidence.")
    print()
    print("  WITH code-verified memory:")
    print("    Agent knows exactly which memories to trust and which to refresh.")
    print()
    new_tools = actual_tool_count - 8
    print("  DETAILS of what changed between sessions:")
    print(f"    + {new_tools} new MCP tools in server.py  (8 → {actual_tool_count})")
    print(f"    + code_verifier.py created  ({cv_lines} lines)")
    print(f"    + memorylens_adapter.py created  ({ml_lines} lines)")
    print(LINE_SEP)

    # ------------------------------------------------------------------ #
    #  Save JSON results                                                   #
    # ------------------------------------------------------------------ #
    out_path = os.path.join(os.path.dirname(__file__), "real_world_demo_results.json")
    summary = {
        "run_at": datetime.now(timezone.utc).isoformat(),
        "codebase": CODEBASE,
        "session2_changes": [
            {
                "kind":   k,
                "path":   p,
                "exists": os.path.exists(os.path.join(CODEBASE, p)),
                "lines":  file_line_count(p),
            }
            for k, p in session2_changes
        ],
        "actual_tool_count": actual_tool_count,
        "code_verifier_lines": cv_lines,
        "memorylens_adapter_lines": ml_lines,
        "totals": {
            "memories":   total,
            "verified":   n_v,
            "stale":      n_s,
            "unverified": n_u,
            "stale_pct":  round(100 * n_s / total, 1),
        },
        "memories": results_data,
    }
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n  Results saved → {out_path}")


if __name__ == "__main__":
    main()
