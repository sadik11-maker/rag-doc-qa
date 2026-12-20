"""The RAG pipeline: chunks -> embeddings -> index -> retrieve -> generate."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .embedders import get_embedder
from .generators import get_generator
from .index import VectorIndex
from .ingest import Chunk, load_chunks


@dataclass
class Source:
    rank: int
    source: str
    score: float
    text: str


@dataclass
class Answer:
    question: str
    answer: str
    sources: list[Source]
    generator: str


class RAGPipeline:
    def __init__(self, docs_dir: str | Path, embedder: str = "minilm", generator: str = "auto",
                 chunk_words: int = 120, overlap_words: int = 30) -> None:
        self.chunks: list[Chunk] = load_chunks(docs_dir, chunk_words, overlap_words)
        texts = [c.text for c in self.chunks]
        self.embedder = get_embedder(embedder).fit(texts)
        self.index = VectorIndex(self.embedder.encode(texts))
        self.generator = get_generator(generator, self.embedder)

    def retrieve(self, question: str, k: int = 3) -> list[Source]:
        hits = self.index.search(self.embedder.encode([question])[0], k)
        return [Source(rank, self.chunks[i].source, score, f"{self.chunks[i].lead} {self.chunks[i].text}".strip())
                for rank, (i, score) in enumerate(hits, 1)]

    def ask(self, question: str, k: int = 3) -> Answer:
        sources = self.retrieve(question, k)
        text = self.generator.generate(question, [s.text for s in sources])
        return Answer(question, text, sources, self.generator.name)
