"""
memorylens.llm.ollama
======================
Ollama HTTP API adapter for MemoryLens LLM operations.

Default model: qwen2.5:3b (fast, good at merge consolidation).
Requires Ollama running locally: https://ollama.com

Usage:
    llm = OllamaLLM()                          # default: qwen2.5:3b, localhost:11434
    llm = OllamaLLM(model="llama3.2", base_url="http://localhost:11434")
    merged = llm.merge("User lives in Austin", "User moved to Seattle")
"""

from __future__ import annotations

import re
from typing import Any

import requests

from .base import LLMAdapter

_DEFAULT_BASE_URL = "http://localhost:11434"
_DEFAULT_MODEL    = "qwen2.5:3b"

_MERGE_SYSTEM = "You consolidate near-duplicate memory statements into one concise memory."

_MERGE_PROMPT_TEMPLATE = (
    "You are a memory consolidation assistant. Given two near-duplicate memory "
    "statements that express the same fact, produce ONE concise merged statement "
    "that preserves ALL information from both. Output ONLY the merged statement, "
    "no explanation.\n\n"
    "Memory A: {text_a}\n"
    "Memory B: {text_b}\n"
    "Merged:"
)


class OllamaLLM(LLMAdapter):
    """
    Calls the Ollama /api/generate endpoint for memory merge operations.
    """

    def __init__(
        self,
        model: str = _DEFAULT_MODEL,
        base_url: str = _DEFAULT_BASE_URL,
        timeout: int = 60,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._generate_url = f"{self.base_url}/api/generate"

    def _call(self, prompt: str, system: str | None = None, max_tokens: int = 120) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_predict": max_tokens,
                "temperature": 0.0,
            },
        }
        if system:
            payload["system"] = system

        resp = requests.post(self._generate_url, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json().get("response", "").strip()

    def merge(self, text_a: str, text_b: str) -> str:
        """
        Use Ollama to merge two near-duplicate memories into one.
        Falls back to rule-based concatenation on any error.
        """
        prompt = _MERGE_PROMPT_TEMPLATE.format(text_a=text_a, text_b=text_b)
        try:
            raw = self._call(prompt, system=_MERGE_SYSTEM, max_tokens=120)
            # Strip any "Merged:" prefix artifact
            merged = re.sub(r"^(Merged:\s*)", "", raw, flags=re.IGNORECASE).strip()
            if merged:
                return merged
        except Exception:
            pass

        # Fallback: prefer the longer, more informative version
        return text_b if len(text_b) >= len(text_a) else text_a

    def complete(self, prompt: str, max_tokens: int = 200) -> str:
        return self._call(prompt, max_tokens=max_tokens)

    def is_available(self) -> bool:
        """Check if Ollama server is reachable."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return resp.status_code == 200
        except Exception:
            return False
