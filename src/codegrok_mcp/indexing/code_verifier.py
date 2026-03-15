"""
Code verification engine for Code-Verified Memory.

Cross-references stored memories against the live CodeGrok AST index and
file system to detect stale references (renamed files, moved functions, etc.).

Design:
- Phase 1: Core verification — file existence, symbol lookup, line-range check
- No external dependencies beyond stdlib + CodeGrok's own SourceRetriever
- Never raises — always returns a result (degrades gracefully)

Usage:
    verifier = CodeVerifier(source_retriever, codebase_path="/path/to/repo")
    result = verifier.verify_memory("auth handler is in src/auth/handler.py")
    # result.confidence: "verified" | "stale" | "unverified"
"""

import logging
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List, Optional, Any

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class CodeReference:
    """
    A single code reference extracted from a memory and its verification status.

    Attributes:
        file_path: Relative path mentioned in the memory (e.g. "src/auth/handler.ts")
        line_range: Optional (start, end) line numbers extracted from the memory
        symbol_name: Optional function/class name mentioned in the memory
        snippet: The actual lines read from disk at that location (None until verified)
        verified_at: ISO-8601 UTC timestamp of when verification ran
        status: "verified" | "stale" | "missing" | "unverified"
    """
    file_path: str
    line_range: Optional[tuple] = None       # (start, end) or None
    symbol_name: Optional[str] = None
    snippet: Optional[str] = None
    verified_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    status: str = "unverified"               # verified | stale | missing | unverified


@dataclass
class VerificationResult:
    """
    The aggregated result of verifying all code references in a memory.

    Attributes:
        confidence: "verified" | "stale" | "unverified"
        references: All CodeReference objects extracted and verified
        stale_reasons: Human-readable reasons why the memory is stale
        suggested_update: Corrected memory text when auto-correction is possible
    """
    confidence: str                          # verified | stale | unverified
    references: List[CodeReference] = field(default_factory=list)
    stale_reasons: List[str] = field(default_factory=list)
    suggested_update: Optional[str] = None


# ---------------------------------------------------------------------------
# Regex patterns
# ---------------------------------------------------------------------------

# File path pattern: captures tokens that look like relative file paths
# Examples: "src/auth/handler.ts", "lib/utils.py", "config.json"
# Requires at least one directory component OR a filename with extension 1-5 chars
_FILE_PATH_RE = re.compile(
    r'(?:^|[\s\'"(,\[{])([a-zA-Z0-9_./-]+\.[a-zA-Z]{1,5})(?:[\s\'")\],}:]|$)'
)

# Inline line-range annotation: "file.py:42" or "file.py:42-58"
_LINE_RANGE_RE = re.compile(
    r'([a-zA-Z0-9_./-]+\.[a-zA-Z]{1,5}):(\d+)(?:-(\d+))?'
)

# Backtick-quoted symbol names: `handleAuth`, `MyClass`
_BACKTICK_SYMBOL_RE = re.compile(r'`([A-Za-z_]\w*)`')

# CamelCase symbol names (UpperCamelCase = likely class/function names)
_CAMEL_CASE_RE = re.compile(r'\b([A-Z][a-zA-Z0-9]{2,})\b')

# snake_case function names: at least 3 chars, contains underscore
_SNAKE_CASE_RE = re.compile(r'\b([a-z][a-z0-9]{1,}(?:_[a-z0-9]+)+)\b')

# File extensions that are almost certainly noise (skip them)
_NOISE_EXTENSIONS = {
    '.md', '.txt', '.rst', '.log', '.json', '.yaml', '.yml',
    '.toml', '.cfg', '.ini', '.env',
}

# Domains/URLs that look like file paths but are not
_URL_NOISE_RE = re.compile(r'https?://')


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class CodeVerifier:
    """
    Verifies code references extracted from memory text against the live
    CodeGrok index and file system.

    Args:
        source_retriever: An initialized CodeGrok SourceRetriever instance
                          (or None — verification degrades to "unverified")
        codebase_path: Absolute path to the project root on disk
    """

    def __init__(self, source_retriever: Any, codebase_path: str):
        self.source_retriever = source_retriever
        self.codebase_path = codebase_path

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract_code_references(self, memory_text: str) -> List[CodeReference]:
        """
        Parse memory text and return all plausible code references found in it.

        Extracts:
        - File paths (relative, with extension)
        - Symbol names (backtick-quoted, CamelCase, snake_case)
        - Line ranges embedded as "file.py:42-58"

        Returns an empty list when no references are found.
        """
        refs: List[CodeReference] = []
        seen_paths: set = set()
        seen_symbols: set = set()

        # 1. Line-range annotations take precedence (most specific)
        for match in _LINE_RANGE_RE.finditer(memory_text):
            raw_path = match.group(1)
            if _URL_NOISE_RE.search(raw_path):
                continue
            start_line = int(match.group(2))
            end_line = int(match.group(3)) if match.group(3) else start_line
            norm = _normalize_path(raw_path)
            if norm and norm not in seen_paths:
                seen_paths.add(norm)
                refs.append(CodeReference(
                    file_path=norm,
                    line_range=(start_line, end_line),
                ))

        # 2. Plain file paths (without line numbers)
        for match in _FILE_PATH_RE.finditer(memory_text):
            raw_path = match.group(1).strip()
            if _URL_NOISE_RE.search(raw_path):
                continue
            norm = _normalize_path(raw_path)
            if norm and norm not in seen_paths:
                seen_paths.add(norm)
                refs.append(CodeReference(file_path=norm))

        # 3. Symbol names
        symbol_names: List[str] = []

        for match in _BACKTICK_SYMBOL_RE.finditer(memory_text):
            symbol_names.append(match.group(1))

        for match in _CAMEL_CASE_RE.finditer(memory_text):
            symbol_names.append(match.group(1))

        for match in _SNAKE_CASE_RE.finditer(memory_text):
            symbol_names.append(match.group(1))

        for name in symbol_names:
            if name not in seen_symbols and not _is_noise_word(name):
                seen_symbols.add(name)
                refs.append(CodeReference(
                    file_path="",          # Symbol-only reference; no file path yet
                    symbol_name=name,
                ))

        return refs

    def verify_references(self, refs: List[CodeReference]) -> List[CodeReference]:
        """
        Verify each reference against the file system and/or CodeGrok index.

        Modifies each CodeReference in-place (sets .status and .snippet).
        Returns the same list for chaining convenience.
        """
        verified: List[CodeReference] = []
        for ref in refs:
            try:
                verified.append(self._verify_single(ref))
            except Exception as exc:
                logger.warning("Unexpected error verifying ref %s: %s", ref.file_path, exc)
                ref.status = "unverified"
                verified.append(ref)
        return verified

    def verify_memory(self, memory_text: str) -> VerificationResult:
        """
        Full pipeline: extract references from text → verify each → return result.

        Confidence rules:
        - "unverified"  : no code references found in the text
        - "verified"    : at least one reference found and ALL are verified
        - "stale"       : at least one reference is missing or stale
        """
        if not memory_text or not memory_text.strip():
            return VerificationResult(confidence="unverified")

        refs = self.extract_code_references(memory_text)
        # Filter to refs that are actually checkable (have a path or symbol)
        checkable = [r for r in refs if r.file_path or r.symbol_name]

        if not checkable:
            return VerificationResult(confidence="unverified", references=[])

        verified_refs = self.verify_references(checkable)

        stale_reasons: List[str] = []
        for ref in verified_refs:
            if ref.status == "missing":
                label = ref.file_path or ref.symbol_name or "unknown"
                stale_reasons.append(f"file or symbol not found: {label}")
            elif ref.status == "stale":
                label = ref.file_path or ref.symbol_name or "unknown"
                stale_reasons.append(f"content changed at: {label}")

        if stale_reasons:
            confidence = "stale"
        elif all(r.status == "verified" for r in verified_refs):
            confidence = "verified"
        else:
            # Mix of verified + unverified (symbol-only refs that weren't in index)
            confidence = "unverified"

        return VerificationResult(
            confidence=confidence,
            references=verified_refs,
            stale_reasons=stale_reasons,
            suggested_update=None,   # Phase 2: auto-correction
        )

    def check_staleness_batch(
        self,
        memories: List[dict],
        changed_files: List[str],
        deleted_files: List[str],
    ) -> List[dict]:
        """
        After a reindex, identify which memories reference files that changed
        or were deleted.

        Args:
            memories: List of memory dicts (must have "id" and "content" keys)
            changed_files: Absolute or relative paths of modified files
            deleted_files: Absolute or relative paths of deleted files

        Returns:
            List of dicts: {"memory_id": str, "status": "stale", "reason": str}
            Only memories that are now stale are included.
        """
        if not memories:
            return []

        # Normalise file lists to base names + relative forms for fast lookup
        affected = _build_affected_set(changed_files + deleted_files, self.codebase_path)
        deleted_set = _build_affected_set(deleted_files, self.codebase_path)

        results: List[dict] = []
        for memory in memories:
            memory_id = memory.get("id", "")
            content = memory.get("content", "")
            if not content:
                continue

            refs = self.extract_code_references(content)
            file_refs = [r for r in refs if r.file_path]

            for ref in file_refs:
                norm = ref.file_path.lstrip("/")
                if norm in affected:
                    reason = (
                        "file deleted" if norm in deleted_set else "file modified"
                    )
                    results.append({
                        "memory_id": memory_id,
                        "status": "stale",
                        "reason": reason,
                        "file": norm,
                    })
                    break  # one stale hit per memory is enough

        return results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _verify_single(self, ref: CodeReference) -> CodeReference:
        """Verify one CodeReference. Sets ref.status and ref.snippet."""
        ref.verified_at = datetime.now(timezone.utc).isoformat()

        # ---- File-path verification ----
        if ref.file_path:
            abs_path = _resolve_abs(ref.file_path, self.codebase_path)
            if abs_path is None or not os.path.exists(abs_path):
                ref.status = "missing"
                return ref

            # File exists — optionally check line range
            if ref.line_range:
                snippet = _read_lines(abs_path, ref.line_range[0], ref.line_range[1])
                if snippet is None:
                    ref.status = "missing"   # Line range out of bounds
                else:
                    ref.snippet = snippet
                    ref.status = "verified"
                return ref

            # File exists, no line range to check
            ref.status = "verified"

        # ---- Symbol-name verification (via CodeGrok index) ----
        if ref.symbol_name:
            if self.source_retriever is None:
                # No index available — can't confirm or deny
                ref.status = "unverified"
                return ref

            try:
                found = self._symbol_in_index(ref.symbol_name)
                if found:
                    if not ref.file_path:
                        # Symbol-only ref: update file_path from index result
                        ref.file_path = found.get("filepath", "")
                    ref.status = "verified"
                else:
                    # Symbol not in index — if we already verified the file above,
                    # keep "verified"; otherwise mark as missing
                    if ref.status != "verified":
                        ref.status = "missing"
            except Exception as exc:
                logger.debug("Symbol lookup failed for %s: %s", ref.symbol_name, exc)
                if ref.status != "verified":
                    ref.status = "unverified"

        return ref

    def _symbol_in_index(self, symbol_name: str) -> Optional[dict]:
        """
        Look up a symbol name in the CodeGrok ChromaDB collection.

        Returns metadata dict if found, None if not found or index unavailable.
        """
        if self.source_retriever is None:
            return None

        collection = getattr(self.source_retriever, "collection", None)
        if collection is None:
            return None

        try:
            results = collection.get(
                where={"name": symbol_name},
                limit=1,
            )
            if results and results.get("ids") and len(results["ids"]) > 0:
                metadatas = results.get("metadatas", [{}])
                return metadatas[0] if metadatas else {}
        except Exception as exc:
            logger.debug("ChromaDB lookup error for symbol %s: %s", symbol_name, exc)

        return None


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

def _normalize_path(raw: str) -> Optional[str]:
    """
    Clean up a raw path string extracted by regex.

    Returns None if it looks like noise (a URL token, bare domain, etc.).
    """
    raw = raw.strip().strip('"\'')
    if not raw:
        return None
    if _URL_NOISE_RE.search(raw):
        return None
    # Must contain a dot (file extension)
    if '.' not in raw:
        return None
    # Extension check — skip obvious non-code files embedded in prose
    ext = os.path.splitext(raw)[1].lower()
    if ext in _NOISE_EXTENSIONS:
        return None
    # Skip things that look like version numbers: "1.5.0", "3.14"
    if re.match(r'^\d[\d.]+$', raw):
        return None
    return raw


def _resolve_abs(file_path: str, codebase_path: str) -> Optional[str]:
    """
    Resolve a (possibly relative) file path to an absolute path under codebase_path.

    Returns None if the path cannot be resolved safely.
    """
    if not file_path or not codebase_path:
        return None
    try:
        if os.path.isabs(file_path):
            return file_path
        return os.path.join(codebase_path, file_path)
    except Exception:
        return None


def _read_lines(abs_path: str, start: int, end: int) -> Optional[str]:
    """
    Read lines [start, end] (1-indexed, inclusive) from a file.

    Returns the lines joined as a string, or None on any error.
    """
    try:
        with open(abs_path, "r", encoding="utf-8", errors="replace") as fh:
            all_lines = fh.readlines()
        # Convert to 0-indexed
        s = max(0, start - 1)
        e = min(len(all_lines), end)
        if s >= len(all_lines):
            return None
        return "".join(all_lines[s:e])
    except Exception:
        return None


def _build_affected_set(file_list: List[str], codebase_path: str) -> set:
    """
    Build a normalised set of relative paths from a list of absolute or
    relative file paths for fast membership testing.
    """
    affected: set = set()
    for fp in file_list:
        norm = fp.lstrip("/")
        # Also try stripping the codebase prefix to get a true relative path
        if codebase_path:
            cb = codebase_path.rstrip("/") + "/"
            if fp.startswith(cb):
                norm = fp[len(cb):]
        affected.add(norm)
        # Also add just the basename for loose matching
        affected.add(os.path.basename(fp))
    return affected


# Common English words and short tokens that are not symbol names
_NOISE_WORDS = {
    "the", "and", "for", "with", "from", "this", "that", "have", "been",
    "will", "can", "may", "not", "are", "was", "has", "its", "all",
    "The", "And", "For", "With", "From", "This", "That",
    # common programming prose words that look like CamelCase
    "None", "True", "False", "List", "Dict", "Optional", "Any", "Union",
    "Type", "Set", "Tuple", "Int", "Str", "Float", "Bool",
}


def _is_noise_word(name: str) -> bool:
    """Return True if name is too generic to be a meaningful code symbol."""
    if name in _NOISE_WORDS:
        return True
    if len(name) <= 2:
        return True
    return False
