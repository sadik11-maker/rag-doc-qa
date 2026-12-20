"""Turn retrieved chunks into an answer.

- ExtractiveGenerator: no LLM. Picks the sentences closest to the question. Always available.
- OllamaGenerator: a free local LLM through Ollama (https://ollama.com).
- AnthropicGenerator: Claude through the Anthropic API (needs ANTHROPIC_API_KEY).
"""
from __future__ import annotations

import json
import os
import re
import urllib.request

import numpy as np

from .ingest import PRONOUN

SYSTEM_PROMPT = (
    "You answer questions using ONLY the numbered context passages. "
    "Cite the passage number for every claim, like [1] or [2]. "
    "If the passages do not contain the answer, say you don't know. Keep it short."
)


def build_prompt(question: str, passages: list[str]) -> str:
    context = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, 1))
    return f"Context:\n{context}\n\nQuestion: {question}"


class ExtractiveGenerator:
    """Answer with the 2 most relevant sentences from the retrieved passages."""

    name = "extractive"

    def __init__(self, embedder, max_sentences: int = 2) -> None:
        self.embedder = embedder
        self.max_sentences = max_sentences

    def generate(self, question: str, passages: list[str]) -> str:
        # (passage number, all sentences of that passage, position of this sentence)
        sentences: list[tuple[int, list[str], int]] = []
        for i, p in enumerate(passages, 1):
            sents = [s.strip() for s in re.split(r"(?<=[.!?])(?<!\b\d\.)\s+", p) if s.strip()]
            sentences += [(i, sents, n) for n, s in enumerate(sents) if len(s.split()) >= 5]
        if not sentences:
            return "I don't know: the retrieved passages contain no usable sentences."
        vecs = self.embedder.encode([sents[n] for _, sents, n in sentences])
        q = self.embedder.encode([question])[0]
        best = np.argsort(-(vecs @ q))[: self.max_sentences]
        parts: list[str] = []
        for j in sorted(best):
            i, sents, n = sentences[j]
            # "It is the standard fix..." needs the sentences before it that name what "it" is.
            start = n
            while start > 0 and n - start < 2 and PRONOUN.match(sents[start]):
                start -= 1
            text = re.sub(r"^[#\-\s]+", "", " ".join(sents[start : n + 1]))  # drop Markdown bullet/heading marks
            if not any(text in p for p in parts):
                parts.append(f"{text} [{i}]")
        return " ".join(parts)


class OllamaGenerator:
    def __init__(self, model: str | None = None, host: str | None = None) -> None:
        self.model = model or os.getenv("OLLAMA_MODEL", "llama3.2")
        self.host = host or os.getenv("OLLAMA_HOST", "http://localhost:11434")
        self.name = f"ollama:{self.model}"

    def available(self) -> bool:
        try:
            urllib.request.urlopen(f"{self.host}/api/tags", timeout=1)
            return True
        except OSError:
            return False

    def generate(self, question: str, passages: list[str]) -> str:
        body = json.dumps({
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(question, passages)},
            ],
        }).encode()
        req = urllib.request.Request(f"{self.host}/api/chat", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read())["message"]["content"].strip()


class AnthropicGenerator:
    def __init__(self, model: str | None = None) -> None:
        import anthropic

        self.model = model or os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5")
        self.name = f"anthropic:{self.model}"
        self._client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment

    def generate(self, question: str, passages: list[str]) -> str:
        msg = self._client.messages.create(
            model=self.model,
            max_tokens=400,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": build_prompt(question, passages)}],
        )
        return "".join(b.text for b in msg.content if b.type == "text").strip()


def get_generator(kind: str, embedder):
    """kind: extractive | ollama | anthropic | auto (first one that is available)."""
    if kind == "extractive":
        return ExtractiveGenerator(embedder)
    if kind == "ollama":
        return OllamaGenerator()
    if kind == "anthropic":
        return AnthropicGenerator()
    if kind == "auto":
        if os.getenv("ANTHROPIC_API_KEY"):
            return AnthropicGenerator()
        ollama = OllamaGenerator()
        if ollama.available():
            return ollama
        return ExtractiveGenerator(embedder)
    raise ValueError(f"Unknown generator: {kind}")
