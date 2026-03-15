"""
codegrok_mcp.memorylens.guard
==============================
WriteGuard — the main entry point for MemoryLens.

Full write-guard pipeline:
    new_memory
      → retrieve top candidate from store
      → embed both
      → compute 12-feature vector
      → classify interference (binary + type + action)
      → execute action (COMMIT / MERGE / SUPERSEDE / PARTITION)
      → write to store

Usage:
    from codegrok_mcp.memorylens import WriteGuard

    guard = WriteGuard(store="chromadb://./my_memories")
    result = guard.write("User moved to Seattle")
    # result.action            → "SUPERSEDE"
    # result.interference_score → 0.92
    # result.affected          → ["mem_abc123"]

    memories = guard.retrieve("where does the user live?", top_k=3)
"""

from __future__ import annotations

import time
import uuid
import warnings
from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from .actions import MemoryObject, ActionResult, dispatch_action, execute_commit
from .classifier import InterferenceClassifier, build_feature_vector
from .types import MemoryInput, extract_text, extract_metadata

warnings.filterwarnings("ignore")

_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _resolve_store(store):
    """Accept a URI string or a ready-made store/collection object."""
    if isinstance(store, str):
        if store.startswith("chromadb://"):
            from .stores.chromadb import ChromaDBStore
            return ChromaDBStore.from_uri(store)
        raise ValueError(f"Unrecognised store URI: {store!r}. Supported: chromadb://")
    # Assume it already has .add / .update / .delete / .query / .count
    return store


def _resolve_llm(llm):
    """Accept None (→ OllamaLLM default), a string model name, or an LLMAdapter."""
    if llm is None:
        from .llm.ollama import OllamaLLM
        return OllamaLLM()
    if isinstance(llm, str):
        from .llm.ollama import OllamaLLM
        return OllamaLLM(model=llm)
    return llm


class WriteGuard:
    """
    Memory quality middleware.  One object is all you need.

    Args:
        store:       ChromaDB URI string ("chromadb://./path" | "chromadb://:memory:")
                     OR a MemoryStore-compatible object (chromadb.Collection works directly).
        llm:         LLM adapter for MERGE generation. None → OllamaLLM("qwen2.5:3b").
                     Pass False to disable LLM entirely (rule-based fallback only).
        use_llm:     Shorthand bool to disable LLM (overrides llm= when False).
        verbose:     Print pipeline debug info.
    """

    def __init__(
        self,
        store,
        llm=None,
        use_llm: bool = True,
        verbose: bool = False,
    ):
        self.verbose = verbose
        self._store = _resolve_store(store)
        self._llm = _resolve_llm(llm) if use_llm else None

        self._log("Loading embedding model ...")
        self._embedder = SentenceTransformer(_EMBEDDING_MODEL)

        self._log("Loading spaCy NER model ...")
        import spacy
        self._nlp = spacy.load("en_core_web_sm", disable=["parser", "tagger", "lemmatizer"])

        self._log("Loading interference classifiers ...")
        self._clf = InterferenceClassifier()

        self._log("WriteGuard ready.")

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(f"  [WriteGuard] {msg}", flush=True)

    # ── Embedding ─────────────────────────────────────────────────────────────

    def embed(self, text: str) -> np.ndarray:
        return self._embedder.encode([text], convert_to_numpy=True)[0]

    # ── Feature extraction ────────────────────────────────────────────────────

    def compute_features(
        self,
        emb_new: np.ndarray,
        emb_existing: np.ndarray,
        text_new: str,
        text_existing: str,
    ) -> np.ndarray:
        return build_feature_vector(
            emb_a=emb_new,
            emb_b=emb_existing,
            text_a=text_new,
            text_b=text_existing,
            nlp=self._nlp,
        )

    # ── Retrieve top candidate ────────────────────────────────────────────────

    def _find_top_candidate(self, emb_new: np.ndarray) -> tuple[str | None, str | None, dict]:
        """
        Query the store for the closest existing memory to emb_new.

        Returns (existing_id, existing_text, existing_metadata) or (None, None, {}).
        """
        try:
            count = self._store.count()
        except Exception:
            count = 0

        if count == 0:
            return None, None, {}

        results = self._store.query(
            query_embeddings=[emb_new.tolist()],
            n_results=1,
            where={"active": True} if False else None,  # active-filter placeholder
        )

        ids  = results.get("ids", [[]])[0]
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]

        if not ids:
            return None, None, {}

        return ids[0], docs[0], metas[0] if metas else {}

    # ── Core write pipeline ───────────────────────────────────────────────────

    def write(
        self,
        memory: MemoryInput,
        existing_text: Optional[str] = None,
        existing_id: Optional[str] = None,
        existing_metadata: Optional[dict] = None,
    ) -> ActionResult:
        """
        Write a memory through the full guard pipeline.

        Args:
            memory:            New memory — plain string OR typed object
                               (TemporalFact, Preference, Summary, EventLog).
            existing_text:     Override: provide the existing candidate text directly.
                               When None, the guard auto-retrieves the top candidate.
            existing_id:       Override: provide the existing candidate ID directly.
            existing_metadata: Override: provide the existing candidate metadata.

        Returns:
            ActionResult with .action, .interference_score, .affected, etc.
        """
        t0 = time.perf_counter()

        new_text = extract_text(memory)
        new_meta = extract_metadata(memory)
        memory_b = MemoryObject.new(text=new_text, metadata=new_meta)

        # Stage 1: embed
        emb_new = self.embed(new_text)

        # Stage 2: find top candidate (auto-retrieve if not provided)
        if existing_text is None:
            existing_id, existing_text, existing_metadata = self._find_top_candidate(emb_new)

        if existing_text is None:
            # No candidate in store → COMMIT directly
            result = execute_commit(memory_b=memory_b, store=self._store)
            result.latency_ms = (time.perf_counter() - t0) * 1000
            return result

        # Stage 3: features
        emb_existing = self.embed(existing_text)
        features = self.compute_features(emb_new, emb_existing, new_text, existing_text)

        # Stage 4: classify
        prediction = self._clf.predict(features)
        self._log(
            f"binary={prediction['binary_label']} "
            f"type={prediction['interference_type']} "
            f"action={prediction['predicted_action']}"
        )

        # Stage 5: execute action
        memory_a = MemoryObject(
            memory_id=existing_id or str(uuid.uuid4()),
            text=existing_text,
            created_at="",
            metadata=existing_metadata or {},
        )

        result = dispatch_action(
            action=prediction["predicted_action"],
            memory_a=memory_a,
            memory_b=memory_b,
            store=self._store,
            llm=self._llm,
        )

        # Attach pipeline metadata to result
        result.interference_score = prediction["binary_prob"]
        result.interference_type  = prediction["interference_type"]
        result.metadata["pipeline"] = {
            "binary_label":      prediction["binary_label"],
            "binary_prob":       prediction["binary_prob"],
            "interference_type": prediction["interference_type"],
            "predicted_action":  prediction["predicted_action"],
        }
        result.latency_ms = (time.perf_counter() - t0) * 1000

        return result

    def write_batch(self, memories: list[MemoryInput]) -> list[ActionResult]:
        """
        Write a list of memories, one by one (each auto-retrieves its candidate).
        """
        return [self.write(m) for m in memories]

    # ── Retrieve ──────────────────────────────────────────────────────────────

    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        """
        Semantic similarity search.

        Args:
            query:  Natural language query.
            top_k:  Number of results to return.

        Returns:
            List of dicts with keys: id, text, metadata, distance.
        """
        emb = self.embed(query)
        results = self._store.query(
            query_embeddings=[emb.tolist()],
            n_results=top_k,
        )

        ids    = results.get("ids", [[]])[0]
        docs   = results.get("documents", [[]])[0]
        metas  = results.get("metadatas", [[]])[0]
        dists  = results.get("distances", [[]])[0]

        out = []
        for i, mem_id in enumerate(ids):
            out.append({
                "id":       mem_id,
                "text":     docs[i] if i < len(docs) else "",
                "metadata": metas[i] if i < len(metas) else {},
                "distance": dists[i] if i < len(dists) else None,
            })
        return out

    # ── Convenience properties ────────────────────────────────────────────────

    @property
    def store(self):
        """Direct access to the underlying MemoryStore."""
        return self._store

    @property
    def count(self) -> int:
        """Number of memories currently in the store."""
        return self._store.count()
