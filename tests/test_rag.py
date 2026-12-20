from pathlib import Path

import numpy as np
import pytest

from rag import RAGPipeline
from rag.index import VectorIndex
from rag.ingest import chunk_text

DOCS = Path(__file__).resolve().parent.parent / "data" / "sample_docs"


def test_chunks_cut_at_sentences_with_overlap():
    # 30 sentences of 10 words each
    sentences = [" ".join(f"s{i}w{j}" for j in range(9)) + f" end{i}." for i in range(30)]
    chunks = chunk_text(" ".join(sentences), chunk_words=100, overlap_words=20)
    assert all(c.endswith(".") for c in chunks)  # never cut mid-sentence
    assert all(len(c.split()) <= 100 for c in chunks)
    assert chunks[1].startswith(sentences[8])  # last 2 sentences (20 words) carried over
    assert chunks[-1].endswith("end29.")  # nothing lost at the end
    joined = " ".join(chunks)
    assert all(s in joined for s in sentences)


def test_chunk_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_text("a b c", chunk_words=10, overlap_words=10)


def test_empty_text_gives_no_chunks():
    assert chunk_text("   ") == []


@pytest.mark.parametrize("use_faiss", [True, False])
def test_index_returns_nearest_first(use_faiss):
    vecs = np.eye(4, dtype="float32")
    idx = VectorIndex(vecs, use_faiss=use_faiss)
    hits = idx.search(np.array([0, 0.9, 0.1, 0], dtype="float32"), k=2)
    assert [i for i, _ in hits] == [1, 2]


def test_pipeline_answers_with_citation_offline():
    pipe = RAGPipeline(DOCS, embedder="tfidf", generator="extractive")
    ans = pipe.ask("What is temperature scaling?", k=3)
    assert ans.sources[0].source == "calibration.md"
    assert "[" in ans.answer and "]" in ans.answer  # cites a passage
    assert ans.generator == "extractive"


def test_chunk_opening_with_it_keeps_the_sentence_that_names_it():
    pipe = RAGPipeline(DOCS, embedder="tfidf", generator="extractive")
    cut = [c for c in pipe.chunks if c.text.startswith("It does not change the ranking")]
    assert cut and "Temperature scaling" in cut[0].lead


def test_missing_folder_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        RAGPipeline(tmp_path, embedder="tfidf", generator="extractive")
