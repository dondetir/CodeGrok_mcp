"""
MCP Server for CodeGrok - Semantic code search, call graph analysis, and source retrieval.

This module provides an MCP server that exposes CodeGrok's semantic search
and call graph functionality through the Model Context Protocol using stdio transport.

Usage:
    codegrok-mcp  # Run as stdio MCP server

Tools:
    - learn: Index a codebase (smart mode: auto-detects existing index)
        - mode='auto': Incremental reindex if exists, full index if new
        - mode='full': Force complete re-index
        - mode='load_only': Just load existing index
    - get_sources: Semantic search for code
    - get_callees: Find functions called by a symbol (downstream dependencies)
    - get_callers: Find functions that call a symbol (upstream dependencies)
    - get_stats: Get indexing statistics
    - list_supported_languages: List supported file extensions
"""

from typing import Optional, List, Dict, Any, Annotated, Callable
from pathlib import Path
import asyncio

from fastmcp import FastMCP, Context
from fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from codegrok_mcp.mcp.state import get_state
# Lazy import SourceRetriever to avoid heavy startup cost
# from codegrok_mcp.indexing.source_retriever import SourceRetriever, SUPPORTED_EXTENSIONS
from codegrok_mcp.parsers.language_configs import EXTENSION_MAP

# ---------------------------------------------------------------------------
# MemoryLens integration — native subpackage, always available
# ---------------------------------------------------------------------------
from codegrok_mcp.indexing.memorylens_adapter import MemoryLensAdapter  # noqa: F401
from codegrok_mcp.indexing.memory_metrics import MetricsCollector, WriteMetric  # noqa: F401
from codegrok_mcp.indexing.memory_router import MemoryRouter  # noqa: F401

# Derived supported extensions list (lightweight)
SUPPORTED_EXTENSIONS = sorted(list(EXTENSION_MAP.keys()))


# Storage constants (same as CLI)
CODEGROK_DIR = '.codegrok'
CHROMA_DIR = 'chroma'
METADATA_FILE = 'metadata.json'

# Initialize FastMCP server
mcp = FastMCP(
    name="CodeGrok",
    instructions="""CodeGrok: Semantic code search + call graph analysis + project memory.

🚀 START: Call 'learn' with codebase path to enable all features.

CODE SEARCH (after learn):
• get_sources - Find relevant code using natural language queries
• get_stats - Check index status (files, symbols, chunks indexed)
• list_supported_languages - See supported file extensions

CALL GRAPH ANALYSIS (after learn):
• get_callees - Find what functions a symbol calls (downstream dependencies)
• get_callers - Find what functions call a symbol (upstream dependencies)

PROJECT MEMORY (after learn):
• remember - Store decisions, preferences, notes, status updates
• recall - Retrieve memories by semantic search
• forget - Remove outdated information (⚠️ destructive)
• memory_stats - View memory statistics

MEMORY REPLACES .md FILES FOR:
- Architecture decisions ("We chose PostgreSQL because...")
- User preferences ("Uses 4-space indent, prefers functional style")
- Project status ("Auth module blocked on DB schema review")
- Key discussions ("Discussed auth flow on 2025-01-15")
- Documentation notes ("API returns paginated results, max 100")

TYPICAL WORKFLOW:
1. learn(path="/project") - Index codebase (required first step)
2. recall("user preferences") - Check existing context
3. remember("Decision: Using Redis for caching", memory_type="decision")
4. get_sources("authentication flow") - Find relevant code
5. get_callers("authenticate_user") - Find where auth is used
6. get_callees("process_login") - Understand login dependencies"""
)


def _get_codegrok_paths(codebase_path: Path) -> Dict[str, Path]:
    """Get paths to .codegrok storage locations."""
    codegrok_dir = codebase_path / CODEGROK_DIR
    return {
        'codegrok_dir': codegrok_dir,
        'chroma_path': codegrok_dir / CHROMA_DIR,
        'metadata_path': codegrok_dir / METADATA_FILE,
    }


def _has_valid_index(paths: Dict[str, Path]) -> bool:
    """Check if a valid CodeGrok index exists at the given paths."""
    return (
        paths['codegrok_dir'].exists() and
        paths['metadata_path'].exists() and
        paths['chroma_path'].exists()
    )


def _init_memorylens(state) -> bool:
    """
    Lazily initialise MemoryLensAdapter, MetricsCollector, and MemoryRouter
    on the session state.

    Called on first remember/recall after memory_retriever is already set up.
    Safe to call multiple times — returns immediately if already initialised.

    Returns:
        True if MemoryRouter is (now) available on state, False otherwise.
    """
    if state.has_memorylens:
        return True
    if state.memory_retriever is None:
        return False

    try:
        paths = _get_codegrok_paths(state.codebase_path)
        metrics_path = str(paths['chroma_path'].parent / "memory_metrics.json")
        adapter = MemoryLensAdapter(memory_retriever=state.memory_retriever)
        metrics = MetricsCollector(persist_path=metrics_path)
        state.memory_router = MemoryRouter(
            raw_retriever=state.memory_retriever,
            lens_adapter=adapter,
            metrics_collector=metrics,
            enabled=state.memorylens_enabled,
        )
        return True
    except Exception:
        # MemoryLens init failure must never break existing tools
        return False


def _create_learn_progress_callback(ctx: Context, loop) -> Callable:
    """Create a progress callback that reports indexing progress to MCP client."""
    def callback(event_type: str, data: dict):
        progress = 0
        message = ""

        if event_type == "files_found":
            progress = 5
            message = f"Found {len(data['files'])} files..."
        elif event_type == "parsing_start":
            progress = 10
            message = f"Parsing {data['total']} files..."
        elif event_type == "chunks_created":
            progress = 30
            message = f"Created {data['total']} code chunks..."
        elif event_type == "embedding_start":
            progress = 35
            message = f"Generating embeddings for {data['total']} chunks..."
        elif event_type == "embedding_progress":
            # Scale embedding progress (35-95%)
            pct = data['current'] / data['total'] if data['total'] > 0 else 1
            progress = 35 + int(pct * 60)
            message = f"Embedding... ({data['current']}/{data['total']} chunks)"
        elif event_type == "complete":
            progress = 100
            message = "Indexing complete!"

        if progress > 0:
            asyncio.run_coroutine_threadsafe(
                ctx.report_progress(progress, 100, message),
                loop
            )
    return callback


def _create_relearn_progress_callback(ctx: Context, loop) -> Callable:
    """Create a progress callback that reports reindexing progress to MCP client."""
    def callback(event_type: str, data: dict):
        progress = 0
        message = ""

        if event_type == "changes_detected":
            progress = 10
            message = f"Found {data['new']} new, {data['modified']} modified files..."
        elif event_type == "parsing_start":
            progress = 20
            message = f"Parsing {data['total']} changed files..."
        elif event_type == "embedding_start":
            progress = 40
            message = f"Updating embeddings for {data['total']} chunks..."
        elif event_type == "complete":
            progress = 100
            message = "Re-indexing complete!"

        if progress > 0:
            asyncio.run_coroutine_threadsafe(
                ctx.report_progress(progress, 100, message),
                loop
            )
    return callback


@mcp.tool(
    name="learn",
    description="""Index a codebase for semantic search. REQUIRED FIRST STEP before using any other tool.

Modes:
- auto (default): Smart detection. If index exists, updates incrementally. If new, does full index.
- full: Force complete re-index (destroys existing index).
- load_only: Just load existing index without any indexing.

Creates a .codegrok/ folder in the codebase directory.""",
    annotations=ToolAnnotations(
        readOnlyHint=False,     # Creates/modifies .codegrok/ directory
        destructiveHint=False,  # Doesn't destroy user data (only index data)
        idempotentHint=True,    # Safe to re-run on same path
        openWorldHint=False     # Only accesses local filesystem
    )
)
async def learn(
    path: Annotated[str, Field(description="Absolute path to the codebase directory to index")],
    mode: Annotated[
        str,
        Field(description="Indexing mode: 'auto' (smart detection), 'full' (force re-index), 'load_only' (just load)")
    ] = "auto",
    file_extensions: Annotated[
        Optional[List[str]],
        Field(description="Optional list of file extensions to include (e.g., ['.py', '.js']). Defaults to all supported extensions.")
    ] = None,
    embedding_model: Annotated[
        str,
        Field(description="Embedding model to use (default: coderankembed)")
    ] = "coderankembed",
    ctx: Context = None
) -> Dict[str, Any]:
    """Index a codebase with smart mode detection."""
    state = get_state()

    # Validate mode
    valid_modes = ("auto", "full", "load_only")
    if mode not in valid_modes:
        raise ToolError(f"Invalid mode '{mode}'. Must be one of: {valid_modes}")

    # Validate path
    codebase_path = Path(path).resolve()
    if not codebase_path.exists():
        raise ToolError(f"Path does not exist: {codebase_path}")
    if not codebase_path.is_dir():
        raise ToolError(f"Path is not a directory: {codebase_path}")

    # Get storage paths
    paths = _get_codegrok_paths(codebase_path)
    has_existing = _has_valid_index(paths)

    # Handle load_only mode
    if mode == "load_only":
        if not has_existing:
            raise ToolError(
                f"No existing index found at {codebase_path}. "
                "Use mode='auto' or mode='full' to create one."
            )
        return await _load_existing_index(codebase_path, paths, state, embedding_model)

    # Handle auto mode with existing index -> incremental reindex
    if mode == "auto" and has_existing:
        return await _incremental_reindex(codebase_path, paths, state, embedding_model, ctx)

    # Full index: mode == "full" OR (mode == "auto" and no existing index)
    return await _full_index(codebase_path, paths, state, file_extensions, embedding_model, ctx)


async def _load_existing_index(
    codebase_path: Path,
    paths: Dict[str, Path],
    state,
    embedding_model: str
) -> Dict[str, Any]:
    """Load an existing index without any reindexing."""
    from codegrok_mcp.indexing.source_retriever import SourceRetriever

    retriever = SourceRetriever(
        codebase_path=str(codebase_path),
        embedding_model=embedding_model,
        verbose=False,
        persist_path=str(paths['chroma_path'])
    )

    if not retriever.load_existing_index():
        raise ToolError(f"Failed to load index from {paths['chroma_path']}")

    metadata = retriever.load_metadata(str(paths['metadata_path']))
    stats = metadata.get('stats', {}) if metadata else {}
    indexed_at = metadata.get('indexed_at') if metadata else None

    state.retriever = retriever
    state.codebase_path = codebase_path

    return {
        "success": True,
        "mode_used": "load_only",
        "message": f"Loaded existing index for {codebase_path.name}",
        "stats": stats,
        "indexed_at": indexed_at
    }


async def _incremental_reindex(
    codebase_path: Path,
    paths: Dict[str, Path],
    state,
    embedding_model: str,
    ctx: Context = None
) -> Dict[str, Any]:
    """Load existing index and perform incremental reindex."""
    from codegrok_mcp.indexing.source_retriever import SourceRetriever

    retriever = SourceRetriever(
        codebase_path=str(codebase_path),
        embedding_model=embedding_model,
        verbose=False,
        persist_path=str(paths['chroma_path'])
    )

    if not retriever.load_existing_index():
        raise ToolError(f"Failed to load existing index from {paths['chroma_path']}")

    # Load metadata to get file mtimes for incremental detection
    retriever.load_metadata(str(paths['metadata_path']))

    # Create progress callback if context available
    progress_callback = None
    if ctx:
        loop = asyncio.get_event_loop()
        progress_callback = _create_relearn_progress_callback(ctx, loop)

    # Perform incremental reindex
    result = retriever.incremental_reindex(progress_callback=progress_callback)

    # Save updated metadata
    retriever.save_metadata(str(paths['metadata_path']))

    state.retriever = retriever
    state.codebase_path = codebase_path

    return {
        "success": True,
        "mode_used": "incremental",
        "message": f"Incremental reindex complete for {codebase_path.name}",
        **result
    }


async def _full_index(
    codebase_path: Path,
    paths: Dict[str, Path],
    state,
    file_extensions: Optional[List[str]],
    embedding_model: str,
    ctx: Context = None
) -> Dict[str, Any]:
    """Perform full index (creates or replaces existing index)."""
    from codegrok_mcp.indexing.source_retriever import SourceRetriever

    # Create .codegrok directory
    paths['codegrok_dir'].mkdir(parents=True, exist_ok=True)

    # Create progress callback if context available
    progress_callback = None
    if ctx:
        loop = asyncio.get_event_loop()
        progress_callback = _create_learn_progress_callback(ctx, loop)

    retriever = SourceRetriever(
        codebase_path=str(codebase_path),
        embedding_model=embedding_model,
        verbose=False,
        persist_path=str(paths['chroma_path'])
    )

    # Index the codebase with progress reporting
    extensions = file_extensions if file_extensions else SUPPORTED_EXTENSIONS
    retriever.index_codebase(file_extensions=extensions, progress_callback=progress_callback)

    # Report saving phase
    if ctx:
        await ctx.report_progress(95, 100, "Saving index...")

    # Save metadata
    retriever.save_metadata(str(paths['metadata_path']))

    # Update state
    state.retriever = retriever
    state.codebase_path = codebase_path

    return {
        "success": True,
        "mode_used": "full",
        "message": f"Successfully indexed {codebase_path.name}",
        "stats": retriever.get_stats()
    }


@mcp.tool(
    name="get_sources",
    description="""Get source code references relevant to a query using semantic search. Requires 'learn' first.

Supports optional filtering by language and symbol type. Returns ranked code chunks with file paths, line numbers, and relevance scores.

Reranking (enabled by default):
- Improves precision by using a cross-encoder to rerank initial results
- Fetches 3x more candidates (min 25), then reranks to top N
- Adds 'rerank_score' to metadata for transparency
- Disable with use_reranker=false for faster but less accurate results

Examples:
- Find auth code: get_sources(question="authentication login flow")
- Find Python classes: get_sources(question="user model", language="python", symbol_type="class")
- Fast search without reranking: get_sources(question="api handlers", use_reranker=false)""",
    annotations=ToolAnnotations(
        readOnlyHint=True,      # Only reads from index
        idempotentHint=True,    # Same query returns same results
        openWorldHint=False     # Only accesses local ChromaDB
    )
)
def get_sources(
    question: Annotated[str, Field(description="Natural language question or search query")],
    n_results: Annotated[
        int,
        Field(description="Number of source references to return (default: 10)", ge=1, le=50)
    ] = 10,
    language: Annotated[
        Optional[str],
        Field(description="Filter by language (e.g., 'python', 'javascript', 'typescript')")
    ] = None,
    symbol_type: Annotated[
        Optional[str],
        Field(description="Filter by symbol type (e.g., 'function', 'class', 'method')")
    ] = None,
    use_reranker: Annotated[
        bool,
        Field(description="Enable cross-encoder reranking for better precision (default: true)")
    ] = True,
    reranker_model: Annotated[
        str,
        Field(description="Reranker model to use: 'ms-marco-minilm' (fast) or 'ms-marco-distilbert' (accurate)")
    ] = "ms-marco-minilm"
) -> Dict[str, Any]:
    """Get source references for a question with optional filters and reranking."""
    state = get_state()

    if not state.is_loaded:
        raise ToolError("No codebase loaded. Use 'learn' first.")

    try:
        # get_sources_for_question returns tuple: (doc_results, formatted_sources)
        doc_results, formatted_sources = state.retriever.get_sources_for_question(
            question,
            n_results=n_results,
            language=language,
            symbol_type=symbol_type,
            use_reranker=use_reranker,
            reranker_model=reranker_model
        )

        return {
            "documents": doc_results,      # Full document data with metadata (includes rerank_score if enabled)
            "sources": formatted_sources   # Formatted source references for display
        }

    except Exception as e:
        raise ToolError(f"Failed to get sources: {str(e)}")


@mcp.tool(
    name="get_stats",
    description="""Get statistics about the currently loaded codebase index.

Returns: files indexed, total chunks, symbols by type, languages detected, index creation time.""",
    annotations=ToolAnnotations(
        readOnlyHint=True,      # Only reads metadata
        idempotentHint=True,    # Same state = same results
        openWorldHint=False     # Only accesses local state
    )
)
def get_stats() -> Dict[str, Any]:
    """Get indexing statistics."""
    state = get_state()

    if not state.is_loaded:
        return {
            "loaded": False,
            "codebase_path": None,
            "stats": None
        }

    return {
        "loaded": True,
        "codebase_path": str(state.codebase_path),
        "stats": state.retriever.get_stats()
    }


@mcp.tool(
    name="list_supported_languages",
    description="""List all programming languages and file extensions supported by CodeGrok.

Returns extensions grouped by language. Currently supports: Python, JavaScript, TypeScript, Go, Rust, Java, C, C++, Ruby, and more.""",
    annotations=ToolAnnotations(
        readOnlyHint=True,      # Returns static data
        idempotentHint=True,    # Always same result
        openWorldHint=False     # No external access
    )
)
def list_supported_languages() -> Dict[str, Any]:
    """List supported file extensions and languages."""
    # Group extensions by language
    languages: Dict[str, List[str]] = {}
    for ext, lang in EXTENSION_MAP.items():
        if lang not in languages:
            languages[lang] = []
        languages[lang].append(ext)

    # Sort extensions within each language
    for lang in languages:
        languages[lang] = sorted(languages[lang])

    return {
        "extensions": sorted(EXTENSION_MAP.keys()),
        "languages": languages
    }


# =============================================================================
# Memory Tools (Universal Memory Layer)
# =============================================================================


@mcp.tool(
    name="remember",
    description="""Store a memory for later retrieval. Requires 'learn' first to set project context.

Memory types:
- conversation: Chat history, Q&A exchanges, discussion summaries
- status: Project status updates, blockers, progress notes
- decision: Architecture decisions, technical choices, rationale
- preference: User preferences, coding style, tool settings
- doc: Documentation snippets, README content, API docs
- note: General notes, reminders, TODOs

TTL options:
- session: Cleared after 24 hours
- day: Kept for 1 day
- week: Kept for 1 week
- month: Kept for 30 days
- permanent: Never expires (default)

Relationships:
- related_to: List of memory IDs or symbol names this memory relates to
- supersedes: Memory ID that this memory replaces/updates (marks old one as superseded)

Examples:
- Remember user prefers tabs: remember(content="User prefers tabs over spaces", memory_type="preference")
- Remember a blocker: remember(content="Auth blocked on DB schema", memory_type="status", tags=["auth", "blocked"])
- Remember a decision: remember(content="Using JWT with refresh tokens for auth", memory_type="decision", tags=["auth"])
- Update a decision: remember(content="Switched to OAuth2 tokens", memory_type="decision", supersedes="<old-memory-id>")
- Link to code: remember(content="UserAuth class handles login", memory_type="note", related_to=["UserAuth", "login"])
""",
    annotations=ToolAnnotations(
        readOnlyHint=False,     # Writes to ChromaDB
        destructiveHint=False,  # Adds data, doesn't delete
        idempotentHint=False,   # Creates new memory each call
        openWorldHint=False     # Only local storage
    )
)
def remember(
    content: Annotated[str, Field(description="The memory content to store")],
    memory_type: Annotated[
        str,
        Field(description="Type: conversation, status, decision, preference, doc, note")
    ],
    tags: Annotated[
        Optional[List[str]],
        Field(description="Optional tags for filtering (e.g., ['auth', 'backend'])")
    ] = None,
    ttl: Annotated[
        str,
        Field(description="Time-to-live: session, day, week, month, permanent (default)")
    ] = "permanent",
    related_to: Annotated[
        Optional[List[str]],
        Field(description="Optional list of memory IDs or symbol names this memory relates to")
    ] = None,
    supersedes: Annotated[
        Optional[str],
        Field(description="Optional memory ID that this memory replaces/updates")
    ] = None
) -> Dict[str, Any]:
    """Store a new memory with automatic embedding."""
    from codegrok_mcp.indexing.memory_retriever import MemoryRetriever
    from codegrok_mcp.core.models import MemoryType

    state = get_state()

    if not state.codebase_path:
        raise ToolError("No codebase loaded. Use 'learn' first to set project context.")

    # Initialize memory retriever if needed
    if state.memory_retriever is None:
        paths = _get_codegrok_paths(state.codebase_path)
        state.memory_retriever = MemoryRetriever(
            project_path=str(state.codebase_path),
            persist_path=str(paths['chroma_path']),
            verbose=False
        )

    # Validate memory_type
    valid_types = [t.value for t in MemoryType]
    if memory_type not in valid_types:
        raise ToolError(f"Invalid memory_type '{memory_type}'. Must be one of: {valid_types}")

    # Attempt to initialise MemoryRouter (no-op if already done or unavailable)
    _init_memorylens(state)

    # Store memory — route through MemoryRouter when available, else raw
    if state.has_memorylens:
        memory = state.memory_router.remember(
            content=content,
            memory_type=memory_type,
            tags=tags or [],
            ttl=ttl,
            related_to=related_to,
            supersedes=supersedes,
        )
    else:
        memory = state.memory_retriever.remember(
            content=content,
            memory_type=memory_type,
            tags=tags or [],
            ttl=ttl,
            related_to=related_to,
            supersedes=supersedes,
        )

    result: Dict[str, Any] = {
        "success": True,
        "memory_id": memory.id,
        "message": f"Stored {memory_type} memory",
        "tags": memory.tags,
        "related_to": memory.related_to,
        "supersedes": memory.supersedes,
    }
    if state.has_memorylens:
        result["memorylens_active"] = state.memory_router.enabled
    return result


@mcp.tool(
    name="recall",
    description="""Retrieve memories using semantic search. Requires 'learn' first to set project context.

Searches across all stored memories (conversations, status, decisions, etc.)
and returns the most relevant matches. Results include relationship information.

Filters:
- memory_type: Filter by type (conversation, status, decision, preference, doc, note)
- tags: Filter by tags (returns memories matching ANY of the specified tags)
- time_range: Filter by age (today, week, month, all)
- n_results: Number of results to return (default: 5, max: 20)
- include_superseded: Include memories that have been superseded (default: False)

Returned fields include:
- related_to: List of memory IDs or symbol names this memory relates to
- supersedes: Memory ID that this memory replaces (if applicable)
- is_superseded: Boolean indicating if this memory has been superseded
- superseded_by: Memory ID that supersedes this one (if is_superseded is true)

Examples:
- What did we discuss about auth: recall(query="authentication implementation")
- Get current blockers: recall(query="what is blocked", memory_type="status")
- User preferences: recall(query="coding preferences", memory_type="preference")
- Recent decisions: recall(query="architecture decisions", time_range="week")
- Include old decisions: recall(query="auth decisions", include_superseded=True)
""",
    annotations=ToolAnnotations(
        readOnlyHint=True,      # Only reads from memory store
        idempotentHint=True,    # Same query = same results
        openWorldHint=False     # Only accesses local ChromaDB
    )
)
def recall(
    query: Annotated[str, Field(description="Natural language search query")],
    memory_type: Annotated[
        Optional[str],
        Field(description="Filter by type: conversation, status, decision, preference, doc, note")
    ] = None,
    tags: Annotated[
        Optional[List[str]],
        Field(description="Filter by tags (matches any)")
    ] = None,
    n_results: Annotated[
        int,
        Field(description="Number of results (default: 5)", ge=1, le=20)
    ] = 5,
    time_range: Annotated[
        Optional[str],
        Field(description="Time filter: today, week, month, all")
    ] = None,
    include_superseded: Annotated[
        bool,
        Field(description="Include memories that have been superseded (default: False)")
    ] = False,
    source: Annotated[
        str,
        Field(
            description=(
                "Memory store routing (MemoryLens only): "
                "'auto' (default) — guarded store if MemoryLens enabled, else raw; "
                "'raw' — always query raw store; "
                "'guarded' — always query guarded store (requires MemoryLens); "
                "'compare' — return both raw and guarded results side-by-side."
            )
        )
    ] = "auto"
) -> Dict[str, Any]:
    """Retrieve memories using semantic search."""
    from codegrok_mcp.indexing.memory_retriever import MemoryRetriever
    from codegrok_mcp.core.models import MemoryType

    state = get_state()

    if not state.codebase_path:
        raise ToolError("No codebase loaded. Use 'learn' first to set project context.")

    # Initialize memory retriever if needed
    if state.memory_retriever is None:
        paths = _get_codegrok_paths(state.codebase_path)
        state.memory_retriever = MemoryRetriever(
            project_path=str(state.codebase_path),
            persist_path=str(paths['chroma_path']),
            verbose=False
        )

    # Attempt to initialise MemoryRouter (no-op if already done or unavailable)
    _init_memorylens(state)

    # Validate memory_type if provided
    if memory_type:
        valid_types = [t.value for t in MemoryType]
        if memory_type not in valid_types:
            raise ToolError(f"Invalid memory_type '{memory_type}'. Must be one of: {valid_types}")

    # Validate source parameter
    valid_sources = ("auto", "raw", "guarded", "compare")
    if source not in valid_sources:
        raise ToolError(f"Invalid source '{source}'. Must be one of: {valid_sources}")

    # Route through MemoryRouter when available
    if state.has_memorylens and source != "raw":
        memories = state.memory_router.recall(
            query=query,
            source=source,
            n_results=n_results,
            memory_type=memory_type,
            tags=tags,
            time_range=time_range,
            include_superseded=include_superseded,
        )
    else:
        # Fall back to raw retriever (source=="raw" or MemoryRouter not available)
        memories = state.memory_retriever.recall(
            query=query,
            memory_type=memory_type,
            tags=tags,
            n_results=n_results,
            time_range=time_range,
            include_superseded=include_superseded,
        )

    # "compare" returns a dict rather than a list
    if isinstance(memories, dict):
        return {
            "success": True,
            "source": source,
            "raw_count": len(memories.get("raw", [])),
            "guarded_count": len(memories.get("guarded", [])),
            "memories": memories,
        }

    return {
        "success": True,
        "count": len(memories),
        "source": source,
        "memories": memories,
    }


@mcp.tool(
    name="forget",
    description="""⚠️ DESTRUCTIVE: Remove memories matching specified criteria. Requires 'learn' first.

Can delete by:
- Specific memory ID
- Memory type (all of that type)
- Tags (any matching tag)
- Age (older than specified duration)

Examples:
- Forget specific memory: forget(memory_id="abc-123")
- Clear old conversations: forget(memory_type="conversation", older_than="30d")
- Remove by tag: forget(tags=["deprecated", "outdated"])
""",
    annotations=ToolAnnotations(
        readOnlyHint=False,     # Deletes from ChromaDB
        destructiveHint=True,   # ⚠️ PERMANENTLY DELETES data
        idempotentHint=True,    # Re-calling same filter is safe
        openWorldHint=False     # Only local storage
    )
)
def forget(
    memory_id: Annotated[
        Optional[str],
        Field(description="Specific memory ID to delete")
    ] = None,
    memory_type: Annotated[
        Optional[str],
        Field(description="Delete all memories of this type")
    ] = None,
    tags: Annotated[
        Optional[List[str]],
        Field(description="Delete memories with any of these tags")
    ] = None,
    older_than: Annotated[
        Optional[str],
        Field(description="Delete memories older than: 1d, 7d, 30d, 1y")
    ] = None
) -> Dict[str, Any]:
    """Remove memories matching criteria."""
    from codegrok_mcp.indexing.memory_retriever import MemoryRetriever

    state = get_state()

    if not state.codebase_path:
        raise ToolError("No codebase loaded. Use 'learn' first to set project context.")

    if state.memory_retriever is None:
        paths = _get_codegrok_paths(state.codebase_path)
        state.memory_retriever = MemoryRetriever(
            project_path=str(state.codebase_path),
            persist_path=str(paths['chroma_path']),
            verbose=False
        )

    if not any([memory_id, memory_type, tags, older_than]):
        raise ToolError("Must specify at least one filter: memory_id, memory_type, tags, or older_than")

    result = state.memory_retriever.forget(
        memory_id=memory_id,
        memory_type=memory_type,
        tags=tags,
        older_than=older_than
    )

    return {
        "success": True,
        "deleted": result["deleted"],
        "message": f"Deleted {result['deleted']} memories"
    }


@mcp.tool(
    name="memory_stats",
    description="""Get statistics about stored memories for the current project.

Returns: total memories, count by type, count by TTL, oldest/newest memory dates.""",
    annotations=ToolAnnotations(
        readOnlyHint=True,      # Only reads metadata
        idempotentHint=True,    # Same state = same results
        openWorldHint=False     # Only accesses local state
    )
)
def memory_stats() -> Dict[str, Any]:
    """Get memory statistics."""
    from codegrok_mcp.indexing.memory_retriever import MemoryRetriever

    state = get_state()

    if not state.codebase_path:
        return {
            "loaded": False,
            "message": "No codebase loaded. Use 'learn' first."
        }

    if state.memory_retriever is None:
        paths = _get_codegrok_paths(state.codebase_path)
        state.memory_retriever = MemoryRetriever(
            project_path=str(state.codebase_path),
            persist_path=str(paths['chroma_path']),
            verbose=False
        )

    stats = state.memory_retriever.get_stats()

    return {
        "loaded": True,
        "project": str(state.codebase_path),
        **stats
    }


# =============================================================================
# MemoryLens Tools (optional — only useful when MemoryLens is installed)
# =============================================================================


@mcp.tool(
    name="memory_lens_toggle",
    description="""Enable or disable the MemoryLens interference-detection layer at runtime.

When enabled (default), every remember() call is also routed through WriteGuard to detect
near-duplicates, temporal supersessions, and contradictions before writing.
When disabled, remember/recall behave exactly as before MemoryLens was installed.

Requires MemoryLens to be installed; returns an error message if unavailable.

Examples:
- Turn off WriteGuard: memory_lens_toggle(enabled=False)
- Turn it back on:     memory_lens_toggle(enabled=True)
""",
    annotations=ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    ),
)
def memory_lens_toggle(
    enabled: Annotated[bool, Field(description="True to enable MemoryLens, False to disable")]
) -> Dict[str, Any]:
    """Toggle the MemoryLens WriteGuard layer on or off."""
    state = get_state()

    # Persist the desired state so _init_memorylens picks it up on first use
    state.memorylens_enabled = enabled

    if state.has_memorylens:
        state.memory_router.toggle(enabled)

    return {
        "success": True,
        "memorylens_enabled": enabled,
        "message": f"MemoryLens {'enabled' if enabled else 'disabled'}.",
        "memorylens_available": True,
    }


@mcp.tool(
    name="memory_lens_stats",
    description="""Get MemoryLens efficiency metrics.

Returns write counts broken down by WriteGuard action (COMMIT / MERGE / SUPERSEDE / PARTITION),
average interference scores, store sizes for both raw and guarded collections, and
per-call latency percentiles.

Requires MemoryLens to be installed and at least one remember() call to have been made.

Example: memory_lens_stats()
""",
    annotations=ToolAnnotations(
        readOnlyHint=True,
        idempotentHint=True,
        openWorldHint=False,
    ),
)
def memory_lens_stats() -> Dict[str, Any]:
    """Return MemoryLens efficiency metrics as a dict."""
    state = get_state()

    if not state.has_memorylens:
        return {
            "memorylens_available": True,
            "memorylens_initialised": False,
            "message": (
                "MemoryRouter not yet initialised. "
                "Call 'learn' and then 'remember' at least once."
            ),
        }

    stats = state.memory_router.get_stats()
    return {
        "memorylens_available": True,
        "memorylens_initialised": True,
        **stats,
    }


@mcp.tool(
    name="memory_lens_report",
    description="""Get a human-readable MemoryLens comparison report.

Formats a multi-line summary showing:
- Total writes processed by WriteGuard vs. written raw
- Action distribution (COMMIT / MERGE / SUPERSEDE / PARTITION) with percentages
- Average interference score and latency overhead
- Store size comparison (raw "memories" vs. guarded "memories_guarded")

Useful for understanding how MemoryLens is de-duplicating and organising memories.

Example: memory_lens_report()
""",
    annotations=ToolAnnotations(
        readOnlyHint=True,
        idempotentHint=True,
        openWorldHint=False,
    ),
)
def memory_lens_report() -> str:
    """Return a formatted multi-line MemoryLens comparison report."""
    state = get_state()

    if not state.has_memorylens:
        return (
            "MemoryRouter not yet initialised. "
            "Call 'learn' and then 'remember' at least once to see a report."
        )

    stats = state.memory_router.get_stats()
    summary = stats.get("metrics_summary", {})
    action_distribution = summary.get("action_distribution", {})
    total_writes = summary.get("total_writes", 0)
    interventions = summary.get("interventions", 0)
    avg_latency_ms = summary.get("avg_latency_ms", 0.0)
    raw_count = stats.get("raw_store_count", 0)
    guarded_count = stats.get("guarded_store_count", 0)
    enabled = stats.get("memorylens_enabled", False)

    lines = [
        "=== MemoryLens Report ===",
        f"Status          : {'ENABLED' if enabled else 'DISABLED'}",
        "",
        "--- Store Sizes ---",
        f"  Raw store      : {raw_count} memories  (collection: memories)",
        f"  Guarded store  : {guarded_count} memories  (collection: memories_guarded)",
        "",
        "--- Write Statistics ---",
        f"  Total writes   : {total_writes}",
        f"  Interventions  : {interventions}  (MERGE + SUPERSEDE + PARTITION)",
    ]

    if total_writes > 0:
        for action in ("COMMIT", "MERGE", "SUPERSEDE", "PARTITION"):
            count = action_distribution.get(action, 0)
            pct = (count / total_writes * 100) if total_writes > 0 else 0.0
            lines.append(f"  {action:<12} : {count:>4}  ({pct:.1f}%)")
        lines += [
            "",
            "--- Latency ---",
            f"  Avg guard latency: {avg_latency_ms:.1f} ms  (WriteGuard pipeline)",
        ]
    else:
        lines.append("  No writes recorded yet.")

    return "\n".join(lines)


# =============================================================================
# Code-Verified Memory Tools
# =============================================================================

# Optional dependency — graceful fallback if code_verifier is not yet built
try:
    from codegrok_mcp.indexing.code_verifier import CodeVerifier, VerificationResult, CodeReference  # noqa: F401
    CODE_VERIFIER_AVAILABLE = True
except ImportError:
    CODE_VERIFIER_AVAILABLE = False


def _init_code_verifier(state) -> None:
    """
    Lazily initialise CodeVerifier on the session state.

    Safe to call multiple times — returns immediately if already initialised
    or prerequisites are missing (no indexed codebase, dependency not installed).
    """
    if state.code_verifier is not None:
        return
    if not CODE_VERIFIER_AVAILABLE:
        return
    if state.retriever is None:
        return  # need indexed codebase first
    try:
        from codegrok_mcp.indexing.code_verifier import CodeVerifier
        state.code_verifier = CodeVerifier(
            source_retriever=state.retriever,
            codebase_path=str(state.codebase_path)
        )
    except Exception:
        # CodeVerifier init failure must never break existing tools
        pass


@mcp.tool(
    name="verified_remember",
    description="""Store a memory about code with automatic verification against the codebase.

Unlike 'remember', this tool cross-references the memory content against the live
codebase index to confirm that file paths, symbol names, and line references actually
exist. Verified memories are annotated with their grounding evidence and a confidence
score so 'verified_recall' can flag them if the code later changes.

Falls back to plain storage (no error) if the codebase is not yet indexed or the
code-verifier dependency is not installed.

Parameters:
- content: The memory text (may mention file paths, symbol names, or line numbers)
- memory_type: Type of memory (default: "code"); any standard type is accepted
- tags: Optional list of tags for later filtering

Examples:
- verified_remember(content="AuthService.login() is in src/auth/service.py:42")
- verified_remember(content="DB config loaded from config/database.ts", memory_type="code", tags=["db"])
""",
    annotations=ToolAnnotations(
        readOnlyHint=False,     # Writes to ChromaDB
        destructiveHint=False,  # Adds data, doesn't delete
        idempotentHint=False,   # Creates new memory each call
        openWorldHint=False     # Only local storage
    )
)
def verified_remember(
    content: Annotated[str, Field(description="The memory content to store (may reference file paths, symbols, or line numbers)")],
    memory_type: Annotated[
        str,
        Field(description="Type of memory: code, conversation, status, decision, preference, doc, note (default: code)")
    ] = "code",
    tags: Annotated[
        Optional[List[str]],
        Field(description="Optional tags for filtering (e.g., ['auth', 'backend'])")
    ] = None,
) -> Dict[str, Any]:
    """Store a memory with automatic verification against the codebase index."""
    from codegrok_mcp.indexing.memory_retriever import MemoryRetriever
    from datetime import datetime, timezone

    state = get_state()

    if not state.codebase_path:
        raise ToolError("No codebase loaded. Use 'learn' first to set project context.")

    # Initialise memory retriever if needed
    if state.memory_retriever is None:
        paths = _get_codegrok_paths(state.codebase_path)
        state.memory_retriever = MemoryRetriever(
            project_path=str(state.codebase_path),
            persist_path=str(paths['chroma_path']),
            verbose=False
        )

    # Attempt lazy init of CodeVerifier
    _init_code_verifier(state)

    # Build extra metadata for verification results
    extra_metadata: Dict[str, Any] = {}
    verification_info: Dict[str, Any] = {"verifier_available": CODE_VERIFIER_AVAILABLE}

    if state.code_verifier is not None:
        try:
            result = state.code_verifier.verify_memory(content)
            verified_at = datetime.now(timezone.utc).isoformat()
            extra_metadata = {
                "verification_status": result.confidence,
                "code_references": ",".join(ref.file_path for ref in result.references),
                "verified_at": verified_at,
            }
            verification_info = {
                "verifier_available": True,
                "confidence": result.confidence,
                "references_found": len(result.references),
                "stale_reasons": result.stale_reasons,
                "suggested_update": result.suggested_update,
            }
        except Exception as e:
            # Verification failure must never block the write
            verification_info["verifier_error"] = str(e)

    memory = state.memory_retriever.remember(
        content=content,
        memory_type=memory_type,
        tags=tags or [],
        metadata=extra_metadata,
    )

    return {
        "success": True,
        "memory_id": memory.id,
        "message": f"Stored {memory_type} memory with verification",
        "tags": memory.tags,
        "verification": verification_info,
    }


@mcp.tool(
    name="verified_recall",
    description="""Retrieve memories with optional freshness verification against current code state.

Like 'recall', but for each returned memory that carries code references (stored via
'verified_remember'), re-checks whether those references still exist in the current
codebase index and annotates results with a status of 'verified', 'stale', or 'missing'.

Falls back to plain recall (no error) if the codebase is not indexed or the
code-verifier dependency is not installed.

Parameters:
- query: Natural language search query
- n_results: Number of results to return (default: 5)
- reverify: Re-check stored code references against current code (default: True)

Examples:
- verified_recall(query="authentication handler location")
- verified_recall(query="DB connection setup", reverify=False)  # skip re-check
""",
    annotations=ToolAnnotations(
        readOnlyHint=True,      # Only reads from memory store and code index
        idempotentHint=True,    # Same query = same results
        openWorldHint=False     # Only accesses local ChromaDB
    )
)
def verified_recall(
    query: Annotated[str, Field(description="Natural language search query")],
    n_results: Annotated[
        int,
        Field(description="Number of results to return (default: 5)", ge=1, le=20)
    ] = 5,
    reverify: Annotated[
        bool,
        Field(description="Re-check stored code references against current code state (default: True)")
    ] = True,
) -> Dict[str, Any]:
    """Retrieve memories and re-verify their code references against the current index."""
    from codegrok_mcp.indexing.memory_retriever import MemoryRetriever

    state = get_state()

    if not state.codebase_path:
        raise ToolError("No codebase loaded. Use 'learn' first to set project context.")

    # Initialise memory retriever if needed
    if state.memory_retriever is None:
        paths = _get_codegrok_paths(state.codebase_path)
        state.memory_retriever = MemoryRetriever(
            project_path=str(state.codebase_path),
            persist_path=str(paths['chroma_path']),
            verbose=False
        )

    memories = state.memory_retriever.recall(query=query, n_results=n_results)

    # Attempt lazy init of CodeVerifier for re-verification
    if reverify:
        _init_code_verifier(state)

    annotated_memories = []
    for mem in memories:
        annotated = dict(mem)

        if reverify and state.code_verifier is not None:
            # recall() returns flat dicts; fetch raw metadata from ChromaDB
            code_refs_raw = ""
            try:
                mem_id = mem.get("id", "")
                if mem_id and state.memory_retriever and state.memory_retriever.memory_collection:
                    raw_meta = state.memory_retriever.memory_collection.get(
                        ids=[mem_id], include=["metadatas"]
                    )
                    if raw_meta and raw_meta.get("metadatas"):
                        code_refs_raw = raw_meta["metadatas"][0].get("code_references", "")
            except Exception:
                pass

            if code_refs_raw:
                ref_paths = [r.strip() for r in code_refs_raw.split(",") if r.strip()]
                try:
                    result = state.code_verifier.verify_memory(mem.get("content", ""))
                    annotated["verification_status"] = result.confidence
                    annotated["stale_reasons"] = result.stale_reasons
                    annotated["suggested_update"] = result.suggested_update
                    annotated["reverified"] = True
                except Exception as e:
                    annotated["verification_status"] = "unverified"
                    annotated["reverify_error"] = str(e)
                    annotated["reverified"] = False
            else:
                annotated["verification_status"] = "unverified"
                annotated["reverified"] = False
        else:
            # Surface whatever was stored at write time
            stored_status = mem.get("metadata", {}).get("verification_status", "unverified")
            annotated["verification_status"] = stored_status
            annotated["reverified"] = False

        annotated_memories.append(annotated)

    return {
        "success": True,
        "count": len(annotated_memories),
        "reverify_attempted": reverify and state.code_verifier is not None,
        "memories": annotated_memories,
    }


@mcp.tool(
    name="memory_health",
    description="""Scan all code-type memories and report staleness.

Retrieves every memory that was stored with code verification metadata and checks
whether the referenced code still exists in the current index. Returns a summary
of verified, stale, and unverified memories.

Falls back gracefully (no error) if the codebase is not indexed or the
code-verifier dependency is not installed.

Parameters: none

Returns:
- total: total code-type memories scanned
- verified: memories whose code references still check out
- stale: memories whose code references are outdated or missing
- unverified: memories with no code references attached
- stale_details: list of {memory_id, content_preview, stale_reasons} for stale memories
""",
    annotations=ToolAnnotations(
        readOnlyHint=True,      # Only reads from memory store and code index
        idempotentHint=True,    # Same state = same report
        openWorldHint=False     # Only accesses local ChromaDB
    )
)
def memory_health() -> Dict[str, Any]:
    """Scan code memories and report staleness against the current codebase index."""
    from codegrok_mcp.indexing.memory_retriever import MemoryRetriever

    state = get_state()

    if not state.codebase_path:
        return {
            "loaded": False,
            "message": "No codebase loaded. Use 'learn' first.",
        }

    # Initialise memory retriever if needed
    if state.memory_retriever is None:
        paths = _get_codegrok_paths(state.codebase_path)
        state.memory_retriever = MemoryRetriever(
            project_path=str(state.codebase_path),
            persist_path=str(paths['chroma_path']),
            verbose=False
        )

    # Attempt lazy init of CodeVerifier
    _init_code_verifier(state)

    # Collect all memories that have verification metadata or are of type "code"
    try:
        all_memories_raw = state.memory_retriever.collection.get(
            where={"project": state.memory_retriever.project_id},
            include=["documents", "metadatas"]
        )
    except Exception as e:
        return {
            "success": False,
            "message": f"Failed to retrieve memories: {e}",
        }

    total = 0
    verified_count = 0
    stale_count = 0
    unverified_count = 0
    stale_details: List[Dict[str, Any]] = []

    ids = all_memories_raw.get("ids", [])
    docs = all_memories_raw.get("documents", [])
    metas = all_memories_raw.get("metadatas", [])

    for mem_id, doc, meta in zip(ids, docs, metas):
        mem_type = meta.get("memory_type", "")
        has_verification = "verification_status" in meta or "code_references" in meta

        # Only scan code-type memories or those with verification metadata
        if mem_type != "code" and not has_verification:
            continue

        total += 1

        stored_status = meta.get("verification_status", "unverified")
        code_refs_raw = meta.get("code_references", "")

        if not code_refs_raw:
            unverified_count += 1
            continue

        # Re-verify if verifier is available
        if state.code_verifier is not None:
            try:
                result = state.code_verifier.verify_memory(doc)
                if result.confidence == "verified":
                    verified_count += 1
                elif result.confidence in ("stale", "missing"):
                    stale_count += 1
                    stale_details.append({
                        "memory_id": mem_id,
                        "content_preview": doc[:120] + ("..." if len(doc) > 120 else ""),
                        "stale_reasons": result.stale_reasons,
                        "suggested_update": result.suggested_update,
                    })
                else:
                    unverified_count += 1
            except Exception:
                unverified_count += 1
        else:
            # Fall back to stored status
            if stored_status == "verified":
                verified_count += 1
            elif stored_status in ("stale", "missing"):
                stale_count += 1
                stale_details.append({
                    "memory_id": mem_id,
                    "content_preview": doc[:120] + ("..." if len(doc) > 120 else ""),
                    "stale_reasons": [f"stored_status={stored_status}"],
                    "suggested_update": None,
                })
            else:
                unverified_count += 1

    return {
        "loaded": True,
        "code_verifier_available": CODE_VERIFIER_AVAILABLE,
        "code_verifier_active": state.code_verifier is not None,
        "total": total,
        "verified": verified_count,
        "stale": stale_count,
        "unverified": unverified_count,
        "stale_details": stale_details,
    }


# =============================================================================
# Call Graph Tools
# =============================================================================


@mcp.tool(
    name="get_callees",
    description="""Find all functions/methods called by the given symbol. Requires 'learn' first.

This tool analyzes the call graph to show what functions/methods are invoked by a specific symbol.
Useful for understanding dependencies and downstream impacts of code changes.

Examples:
- Find what a function calls: get_callees(symbol_name="process_user_login")
- Analyze method dependencies: get_callees(symbol_name="save_to_database")""",
    annotations=ToolAnnotations(
        readOnlyHint=True,      # Only reads from index
        idempotentHint=True,    # Same query returns same results
        openWorldHint=False     # Only accesses local ChromaDB
    )
)
def get_callees(
    symbol_name: Annotated[str, Field(description="Name of the symbol to find callees for")]
) -> Dict[str, Any]:
    """Find all functions/methods called by the given symbol."""
    state = get_state()

    if not state.is_loaded:
        raise ToolError("No codebase loaded. Use 'learn' first.")

    try:
        result = state.retriever.find_callees(symbol_name)

        if "error" in result and result["error"]:
            return result

        return {
            "success": True,
            **result
        }

    except Exception as e:
        raise ToolError(f"Failed to get callees: {str(e)}")


@mcp.tool(
    name="get_callers",
    description="""Find all functions/methods that call the given symbol. Requires 'learn' first.

This tool performs reverse call graph analysis to identify all places where a function/method is used.
Essential for impact analysis, refactoring, and understanding code dependencies.

Examples:
- Find who calls a function: get_callers(symbol_name="authenticate_user")
- Find method usage: get_callers(symbol_name="validate_input")
- Limit results: get_callers(symbol_name="log_error", max_results=20)""",
    annotations=ToolAnnotations(
        readOnlyHint=True,      # Only reads from index
        idempotentHint=True,    # Same query returns same results
        openWorldHint=False     # Only accesses local ChromaDB
    )
)
def get_callers(
    symbol_name: Annotated[str, Field(description="Name of the symbol to find callers for")],
    max_results: Annotated[
        int,
        Field(description="Maximum number of callers to return (default: 50)", ge=1, le=500)
    ] = 50
) -> Dict[str, Any]:
    """Find all functions/methods that call the given symbol."""
    state = get_state()

    if not state.is_loaded:
        raise ToolError("No codebase loaded. Use 'learn' first.")

    try:
        result = state.retriever.find_callers(symbol_name, max_results=max_results)

        if "error" in result and result["error"]:
            return result

        return {
            "success": True,
            **result
        }

    except Exception as e:
        raise ToolError(f"Failed to get callers: {str(e)}")


def main():  # pragma: no cover
    """Run the MCP server."""
    mcp.run()


if __name__ == "__main__":
    main()
