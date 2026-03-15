"""
memorylens.llm.base
====================
Abstract LLM interface used by WriteGuard for MERGE generation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class LLMAdapter(ABC):
    """
    Minimal interface for LLM operations needed by MemoryLens.

    Implement this to plug in any LLM backend (Ollama, OpenAI, Anthropic, local, etc.)
    """

    @abstractmethod
    def merge(self, text_a: str, text_b: str) -> str:
        """
        Produce a single merged memory from two near-duplicate inputs.

        Args:
            text_a: First memory text.
            text_b: Second memory text.

        Returns:
            A concise merged string preserving all information from both inputs.
        """

    def complete(self, prompt: str, max_tokens: int = 200) -> str:
        """
        Generic completion. Optional — override if needed for custom actions.
        Default raises NotImplementedError.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement complete()")
