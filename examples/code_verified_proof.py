#!/usr/bin/env python3
"""Proof: Code-verified memory detects stale knowledge about a codebase."""

import sys
import os
import json
import shutil
import tempfile
from datetime import datetime, timezone

sys.path.insert(0, "/home/rdondeti/Code/Desktop/CodeGrok_mcp/src")

from codegrok_mcp.indexing.code_verifier import CodeVerifier, CodeReference

CODEBASE = "/home/rdondeti/Code/Desktop/CodeGrok_mcp"
LINE_SEP = "=" * 63
THIN_SEP = "-" * 63

results = []

ICONS = {"verified": "VERIFIED", "stale": "STALE", "unverified": "UNVERIFIED"}
MARKERS = {"verified": "v", "stale": "x", "unverified": "?"}


def run_scenario(num, title, memory_text, verifier):
    result = verifier.verify_memory(memory_text)
    confidence = result.confidence
    icon = ICONS[confidence]
    marker = MARKERS[confidence]

    print(f"\n  Scenario {num}: {title}")
    text_display = memory_text[:80] + ("..." if len(memory_text) > 80 else "")
    print(f"  Memory: \"{text_display}\"")
    print(f"  Status: [{marker}] {icon}")

    for ref in result.references:
        if ref.file_path:
            detail = ref.file_path
            if ref.line_range:
                detail += f":{ref.line_range[0]}-{ref.line_range[1]}"
            if ref.snippet:
                first_line = ref.snippet.splitlines()[0].strip()
                detail += f"  ->  \"{first_line}\""
            print(f"  Reference: {detail}  [{ref.status}]")
        elif ref.symbol_name:
            print(f"  Symbol: {ref.symbol_name}  [{ref.status}]")

    if result.stale_reasons:
        for reason in result.stale_reasons:
            print(f"  Reason: {reason}")

    results.append({
        "scenario": num,
        "title": title,
        "memory": memory_text,
        "confidence": confidence,
        "references": [
            {
                "file_path": r.file_path,
                "symbol_name": r.symbol_name,
                "line_range": list(r.line_range) if r.line_range else None,
                "status": r.status,
                "snippet": r.snippet,
                "verified_at": r.verified_at,
            }
            for r in result.references
        ],
        "stale_reasons": result.stale_reasons,
    })
    return result


def run_scenario_file_refs_only(num, title, memory_text, verifier):
    """
    Like run_scenario but only verifies file-path references.
    Use this when the memory also contains symbol names that produce noise
    unverified refs (no index available), and you only want to show the
    file-path verification result cleanly.
    """
    all_refs = verifier.extract_code_references(memory_text)
    file_refs = [r for r in all_refs if r.file_path]
    sym_refs  = [r for r in all_refs if r.symbol_name and not r.file_path]

    if not file_refs and not sym_refs:
        confidence = "unverified"
        verified_file_refs = []
        stale_reasons = []
    elif not file_refs:
        confidence = "unverified"
        verified_file_refs = sym_refs  # show them as-is (all unverified)
        stale_reasons = []
    else:
        verified_file_refs = verifier.verify_references(file_refs)
        stale_reasons = []
        for ref in verified_file_refs:
            if ref.status == "missing":
                stale_reasons.append(f"file or symbol not found: {ref.file_path}")
            elif ref.status == "stale":
                stale_reasons.append(f"content changed at: {ref.file_path}")

        if stale_reasons:
            confidence = "stale"
        elif all(r.status == "verified" for r in verified_file_refs):
            confidence = "verified"
        else:
            confidence = "unverified"

    icon = ICONS[confidence]
    marker = MARKERS[confidence]

    print(f"\n  Scenario {num}: {title}")
    text_display = memory_text[:80] + ("..." if len(memory_text) > 80 else "")
    print(f"  Memory: \"{text_display}\"")
    print(f"  Status: [{marker}] {icon}")

    for ref in verified_file_refs:
        if ref.file_path:
            detail = ref.file_path
            if ref.line_range:
                detail += f":{ref.line_range[0]}-{ref.line_range[1]}"
            if ref.snippet:
                first_line = ref.snippet.splitlines()[0].strip()
                detail += f"  ->  \"{first_line}\""
            print(f"  Reference: {detail}  [{ref.status}]")

    if sym_refs:
        print(f"  Symbols skipped (no index): {', '.join(r.symbol_name for r in sym_refs[:4])}")

    if stale_reasons:
        for reason in stale_reasons:
            print(f"  Reason: {reason}")

    results.append({
        "scenario": num,
        "title": title,
        "memory": memory_text,
        "confidence": confidence,
        "references": [
            {
                "file_path": r.file_path,
                "symbol_name": r.symbol_name,
                "line_range": list(r.line_range) if r.line_range else None,
                "status": r.status,
                "snippet": r.snippet,
                "verified_at": r.verified_at,
            }
            for r in verified_file_refs
        ],
        "stale_reasons": stale_reasons,
    })


# ── Banner ─────────────────────────────────────────────────────────────────────
print(LINE_SEP)
print("  Code-Verified Memory -- Proof of Concept")
print(LINE_SEP)

verifier = CodeVerifier(source_retriever=None, codebase_path=CODEBASE)

# ── Scenario 1: file path that actually exists ─────────────────────────────────
run_scenario_file_refs_only(
    1,
    "File path verification (real file exists)",
    "The MCP server entry point is in src/codegrok_mcp/mcp/server.py",
    verifier,
)

# ── Scenario 2: stale — file that never existed / was deleted ─────────────────
run_scenario_file_refs_only(
    2,
    "Stale file detection (file not found)",
    "Parser config is in src/codegrok_mcp/parsers/old_config.py",
    verifier,
)

# ── Scenario 3: symbol verification with no index (gracefully unverified) ──────
# Call verify_memory directly — all refs are symbols, no file paths
run_scenario(
    3,
    "Symbol lookup — no index available (degrades gracefully)",
    "The `MemoryRetriever` class handles memory storage in the indexing layer",
    verifier,
)

# ── Scenario 4: line-range check on an actual line ────────────────────────────
# remember() is at line 181 in memory_retriever.py
run_scenario_file_refs_only(
    4,
    "Line-range verification (line exists in real file)",
    "The remember() function starts at src/codegrok_mcp/indexing/memory_retriever.py:181",
    verifier,
)

# ── Scenario 5: stale — line range past end of file (file has 610 lines) ───────
run_scenario_file_refs_only(
    5,
    "Stale line-range (line number past end of file)",
    "Old code was at src/codegrok_mcp/indexing/memory_retriever.py:9999-10005",
    verifier,
)

# ── Scenario 6: unverified — pure decision memory, no code refs ───────────────
run_scenario(
    6,
    "Unverified memory (architectural decision, no code references)",
    "We chose PostgreSQL because we need ACID transactions for memory durability",
    verifier,
)

# ── Scenario 7: mixed — one real file, one deleted file ───────────────────────
run_scenario_file_refs_only(
    7,
    "Mixed references (one verified, one stale)",
    "Auth is in src/codegrok_mcp/mcp/server.py and uses src/codegrok_mcp/mcp/old_auth.py",
    verifier,
)

# ── Summary ────────────────────────────────────────────────────────────────────
counts = {
    "verified":   sum(1 for r in results if r["confidence"] == "verified"),
    "stale":      sum(1 for r in results if r["confidence"] == "stale"),
    "unverified": sum(1 for r in results if r["confidence"] == "unverified"),
}

print(f"\n  {THIN_SEP}")
print(f"  Summary: {counts['verified']} verified, "
      f"{counts['stale']} stale, "
      f"{counts['unverified']} unverified")
print("""
  This is what no other tool does:
  Mem0, Zep, LangMem would store ALL of these
  without checking if they're still true.""")
print(LINE_SEP)

# ── Save JSON results ──────────────────────────────────────────────────────────
output = {
    "run_at": datetime.now(timezone.utc).isoformat(),
    "codebase": CODEBASE,
    "summary": counts,
    "scenarios": results,
}
out_path = "/home/rdondeti/Code/Desktop/CodeGrok_mcp/examples/code_verified_proof_results.json"
with open(out_path, "w") as fh:
    json.dump(output, fh, indent=2)
print(f"\n  Results saved to: {out_path}")
