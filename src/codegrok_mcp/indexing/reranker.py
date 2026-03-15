"""
Cross-encoder reranking service for improved retrieval accuracy.

Cross-encoders provide superior relevance scoring by processing query-document
pairs jointly, unlike bi-encoders (embeddings) which encode them separately.

This results in better ranking precision at the cost of increased compute time.
Recommended usage: fetch 3x more results with bi-encoder, then rerank to top_k.

Performance characteristics:
- Model: ms-marco-MiniLM-L-6-v2 (22.7M params, ~90MB)
- Speed: ~100-150 pairs/sec on CPU, ~500-1000 pairs/sec on GPU
- Use case: Rerank top 20-50 candidates for final precision

Usage:
    from codegrok_mcp.indexing.reranker import get_reranker

    reranker = get_reranker()

    # Rerank search results
    reranked = reranker.rerank(
        query="authentication implementation",
        results=[
            {'text': 'code1', 'metadata': {...}},
            {'text': 'code2', 'metadata': {...}},
        ],
        top_k=5
    )
"""

import gc
import logging
import threading
import time
from typing import Dict, List, Optional, Any

# Lazy imports for optional dependencies
_sentence_transformers = None
_torch = None


def _import_dependencies():
    """Lazy import heavy dependencies."""
    global _sentence_transformers, _torch

    if _sentence_transformers is None:
        try:
            import sentence_transformers
            _sentence_transformers = sentence_transformers
        except ImportError:  # pragma: no cover
            raise ImportError(
                "sentence-transformers is required for reranking. "
                "Install with: pip install sentence-transformers"
            )

    if _torch is None:
        try:
            import torch
            _torch = torch
        except ImportError:  # pragma: no cover
            raise ImportError(
                "PyTorch is required for reranking. "
                "Install with: pip install torch"
            )

    return _sentence_transformers, _torch


# Supported reranking models
RERANKER_MODELS = {
    # Default: Lightweight and fast, well-balanced for code search
    'ms-marco-minilm': {
        'hf_name': 'cross-encoder/ms-marco-MiniLM-L-6-v2',
        'max_length': 512,
        'description': 'Fast and efficient (22.7M params, ~90MB)',
    },
    # More powerful but slower alternative
    'ms-marco-distilbert': {
        'hf_name': 'cross-encoder/ms-marco-distilbert-base-v4',
        'max_length': 512,
        'description': 'Higher accuracy but slower (66M params, ~250MB)',
    },
}

DEFAULT_RERANKER_MODEL = 'ms-marco-minilm'

logger = logging.getLogger(__name__)


class Reranker:
    """
    Cross-encoder reranking service for semantic search results.

    Lazy loads the cross-encoder model on first use and provides
    thread-safe reranking operations with performance monitoring.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        device: Optional[str] = None,
        batch_size: int = 32,
        verbose: bool = False,
    ):
        """
        Initialize reranker service.

        Args:
            model_name: Name of reranking model (see RERANKER_MODELS)
            device: Device to use ('cuda', 'cpu', or None for auto-detect)
            batch_size: Batch size for scoring pairs
            verbose: Print timing and performance information
        """
        self.model_name = model_name
        self.batch_size = batch_size
        self.verbose = verbose

        # Get model config
        if model_name in RERANKER_MODELS:
            self.config = RERANKER_MODELS[model_name]
        else:
            # Assume it's a HuggingFace model name
            self.config = {
                'hf_name': model_name,
                'max_length': 512,
                'description': 'Custom model',
            }

        # Determine device (lazy - only when model loads)
        self._requested_device = device
        self.device = None

        # Thread safety for lazy loading
        self._lock = threading.Lock()
        self._model = None
        self._model_loaded = False

        # Statistics
        self.stats = {
            'total_reranks': 0,
            'total_pairs_scored': 0,
            'total_time': 0.0,
        }

    def _load_model(self):
        """Lazy load the cross-encoder model on first use."""
        if self._model_loaded:
            return

        with self._lock:
            if self._model_loaded:
                return

            _import_dependencies()

            # Determine device
            if self._requested_device is None:
                self.device = 'cuda' if _torch.cuda.is_available() else 'cpu'
            else:
                self.device = self._requested_device

            if self.verbose:
                logger.info(f"Loading reranker: {self.config['hf_name']}")
                logger.info(f"Device: {self.device}")

            # Suppress model loading messages
            import sys
            import io
            old_stdout = sys.stdout
            old_stderr = sys.stderr
            sys.stdout = io.StringIO()
            sys.stderr = io.StringIO()

            try:
                self._model = _sentence_transformers.CrossEncoder(
                    self.config['hf_name'],
                    max_length=self.config['max_length'],
                    device=self.device,
                )
            finally:
                sys.stdout = old_stdout
                sys.stderr = old_stderr

            self._model_loaded = True

            if self.verbose:
                logger.info(f"Reranker loaded: {self.config['description']}")

    def rerank(
        self,
        query: str,
        results: List[Dict[str, Any]],
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Rerank search results using cross-encoder scoring.

        Args:
            query: The search query
            results: List of result dictionaries with 'text' and 'metadata' keys
            top_k: Number of top results to return (default: all results)

        Returns:
            Reranked list of results with added 'rerank_score' in metadata

        Example:
            results = [
                {'text': 'def login(user): ...', 'metadata': {'filepath': 'auth.py'}},
                {'text': 'class User: ...', 'metadata': {'filepath': 'models.py'}},
            ]
            reranked = reranker.rerank("user authentication", results, top_k=5)
        """
        # Handle edge cases
        if not results:
            return []

        if top_k is None:
            top_k = len(results)

        # If requesting more results than available, return all
        top_k = min(top_k, len(results))

        # If only 1 result or top_k >= len(results), no need to rerank
        if len(results) == 1 or top_k >= len(results):
            # Still add rerank_score for consistency
            self._load_model()
            for result in results:
                text = result.get('text', '')
                score = self._score_pair(query, text)
                if 'metadata' not in result:
                    result['metadata'] = {}
                result['metadata']['rerank_score'] = float(score)
            # Sort by score
            results.sort(key=lambda x: x['metadata'].get('rerank_score', 0), reverse=True)
            return results[:top_k]

        start_time = time.time()

        # Load model lazily
        self._load_model()

        # Extract texts from results
        texts = [result.get('text', '') for result in results]

        # Create query-document pairs
        pairs = [[query, text] for text in texts]

        # Score all pairs in batches
        scores = self._model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )

        # Add scores to metadata and create scored results
        scored_results = []
        for result, score in zip(results, scores):
            # Create a copy to avoid mutating original
            result_copy = result.copy()
            if 'metadata' not in result_copy:
                result_copy['metadata'] = {}
            else:
                result_copy['metadata'] = result_copy['metadata'].copy()

            result_copy['metadata']['rerank_score'] = float(score)
            scored_results.append(result_copy)

        # Sort by rerank score (descending)
        scored_results.sort(
            key=lambda x: x['metadata'].get('rerank_score', 0),
            reverse=True
        )

        # Update statistics
        elapsed = time.time() - start_time
        self.stats['total_reranks'] += 1
        self.stats['total_pairs_scored'] += len(pairs)
        self.stats['total_time'] += elapsed

        if self.verbose:
            pairs_per_sec = len(pairs) / elapsed if elapsed > 0 else 0
            logger.info(
                f"Reranked {len(pairs)} pairs in {elapsed:.3f}s "
                f"({pairs_per_sec:.1f} pairs/sec)"
            )

        # Periodic memory cleanup
        if self.stats['total_reranks'] % 100 == 0:
            gc.collect()
            if self.device == 'cuda':  # pragma: no cover
                _torch.cuda.empty_cache()

        # Return top_k results
        return scored_results[:top_k]

    def _score_pair(self, query: str, text: str) -> float:
        """
        Score a single query-document pair.

        Args:
            query: The search query
            text: The document text

        Returns:
            Relevance score (higher is better)
        """
        scores = self._model.predict([[query, text]], show_progress_bar=False)
        return float(scores[0])

    def get_stats(self) -> Dict[str, Any]:
        """Get reranking statistics."""
        stats = self.stats.copy()
        if stats['total_time'] > 0:
            stats['pairs_per_second'] = stats['total_pairs_scored'] / stats['total_time']
        else:
            stats['pairs_per_second'] = 0
        return stats

    def reset_stats(self):
        """Reset statistics."""
        self.stats = {
            'total_reranks': 0,
            'total_pairs_scored': 0,
            'total_time': 0.0,
        }

    def unload(self):
        """Unload model to free memory."""
        with self._lock:
            if self._model is not None:
                del self._model
                self._model = None
                self._model_loaded = False
                gc.collect()
                if self.device == 'cuda':  # pragma: no cover
                    _torch.cuda.empty_cache()


# Singleton instance cache
_reranker_instances: Dict[str, Reranker] = {}
_singleton_lock = threading.Lock()


def get_reranker(
    model_name: str = DEFAULT_RERANKER_MODEL,
    **kwargs
) -> Reranker:
    """
    Get reranker instance for the specified model.

    Uses singleton pattern to avoid loading multiple instances of the same model.

    Args:
        model_name: Reranker model name
        **kwargs: Additional arguments for Reranker

    Returns:
        Reranker instance for the specified model
    """
    global _reranker_instances

    if model_name not in _reranker_instances:
        with _singleton_lock:
            if model_name not in _reranker_instances:
                _reranker_instances[model_name] = Reranker(model_name, **kwargs)

    return _reranker_instances[model_name]


def reset_reranker(model_name: Optional[str] = None):
    """
    Reset reranker instance(s).

    Args:
        model_name: Specific model to reset, or None to reset all
    """
    global _reranker_instances

    with _singleton_lock:
        if model_name is None:
            # Reset all rerankers
            for reranker in _reranker_instances.values():
                reranker.unload()
            _reranker_instances.clear()
        elif model_name in _reranker_instances:
            _reranker_instances[model_name].unload()
            del _reranker_instances[model_name]
