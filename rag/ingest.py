"""Load documents and split them into overlapping chunks."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

SUPPORTED = {".md", ".txt", ".pdf"}
PRONOUN = re.compile(r"(It|This|They|These|That|Its)\b")


@dataclass(frozen=True)
class Chunk:
    id: int
    source: str  # file name
    text: str
    lead: str = ""  # sentences just before the chunk, kept when it opens with "It..."


def read_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader  # imported lazily: only needed for PDFs

        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s]


def lead_in(sentences: list[str], chunk: str, max_sentences: int = 2) -> str:
    """Sentences before `chunk` that say what its opening "It", "This"... refers to.

    The lead is shown to the reader and the answer generator. It is not embedded,
    so it does not change the search.
    """
    if not PRONOUN.match(chunk):
        return ""
    for start in range(1, len(sentences)):
        if " ".join(sentences[start:]).startswith(chunk):
            first = start
            while first > 0 and start - first < max_sentences and PRONOUN.match(sentences[first]):
                first -= 1
            return " ".join(sentences[first:start])
    return ""


def chunk_text(text: str, chunk_words: int = 120, overlap_words: int = 30) -> list[str]:
    """Split text into chunks of about `chunk_words` words, cutting only between sentences.

    Each chunk starts with the last sentences (up to `overlap_words` words) of the
    previous chunk, so context that falls on a boundary is not lost. A single sentence
    longer than `chunk_words` becomes its own chunk.
    """
    if overlap_words >= chunk_words:
        raise ValueError("overlap_words must be smaller than chunk_words")
    sentences = split_sentences(text)
    chunks: list[str] = []
    current: list[str] = []
    for s in sentences:
        if current and sum(len(x.split()) for x in current) + len(s.split()) > chunk_words:
            chunks.append(" ".join(current))
            overlap: list[str] = []
            for prev in reversed(current):  # carry whole sentences, newest first
                if sum(len(x.split()) for x in overlap) + len(prev.split()) > overlap_words:
                    break
                overlap.insert(0, prev)
            current = overlap
        current.append(s)
    if current and (not chunks or " ".join(current) not in chunks[-1]):
        chunks.append(" ".join(current))
    return chunks


def load_chunks(docs_dir: str | Path, chunk_words: int = 120, overlap_words: int = 30) -> list[Chunk]:
    docs_dir = Path(docs_dir)
    files = sorted(p for p in docs_dir.rglob("*") if p.suffix.lower() in SUPPORTED)
    if not files:
        raise FileNotFoundError(f"No .md, .txt or .pdf files in {docs_dir}")
    chunks: list[Chunk] = []
    for path in files:
        content = read_file(path)
        sentences = split_sentences(content)
        for text in chunk_text(content, chunk_words, overlap_words):
            chunks.append(Chunk(len(chunks), path.name, text, lead_in(sentences, text)))
    return chunks
