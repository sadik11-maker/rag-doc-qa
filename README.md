# RAG document Q&A

**[▶ Try the live demo](https://sayeed-rag-docs.streamlit.app)** (runs in extractive mode, without an LLM; it may take a minute to wake up)

Ask questions about your own documents and get answers **with citations**. This is a retrieval-augmented generation (RAG) pipeline built from the parts, so every step can be seen and measured. It includes a retrieval evaluation that compares keyword search with semantic search.

![Screenshot of the app](docs/screenshot.jpg)

- **Your documents:** Markdown, text or PDF. Upload them in the app, or point the CLI at a folder.
- **Two retrievers:** TF-IDF keyword baseline vs `all-MiniLM-L6-v2` sentence embeddings, both stored in a FAISS index.
- **Three ways to write the answer:**
  - Claude (Anthropic API)
  - A free local model through Ollama
  - An **extractive mode that needs no LLM and no API key**, so anyone can run it
- **Measured:** hit rate and MRR on a hand-written question set, plus unit tests.

## Results

24 questions, each worded differently from the document text (e.g. *"How does switching off random neurons during training help?"* for a passage about dropout), over 6 documents (18 chunks):

| Retriever | Hit@1 | Hit@3 | MRR | ms / query (CPU) |
|---|---|---|---|---|
| TF-IDF (keywords) | 0.88 | 0.92 | 0.896 | 2.3 |
| all-MiniLM-L6-v2 (semantic) | **0.92** | **1.00** | **0.951** | 36.5 |

- **Semantic search found the right document in the top 3 for every question.** Keyword search missed 2 of 24 entirely. One example: it answered the dropout question from the metrics document, because no words overlapped.
- Semantic search was about 15× slower per query in this run. Speed depends on what else the laptop is doing: in a later run it took 86 ms against 1.5 ms. Accuracy was identical in both runs.
- **Cutting chunks only between sentences** raised MiniLM's Hit@1 from 0.88 to 0.92 and its MRR from 0.931 to 0.951, compared with plain fixed-size word windows.
- Remaining misses and the full list are in [`eval/results.md`](eval/results.md).

These numbers come from a small set of documents I wrote. They show the method and the comparison. They are not a benchmark.

## How it works

1. **Ingest** (`rag/ingest.py`): read each file and split it into chunks of about 120 words. Cuts happen only between sentences. Each chunk repeats the last ~30 words of the previous one, so an idea that falls on a boundary is not lost. If a chunk still opens with "It…" or "This…", the sentence that names the subject is kept next to it for the reader and the generator, but is not embedded.
2. **Embed** (`rag/embedders.py`): turn every chunk into a vector. TF-IDF counts weighted words. MiniLM is a small pretrained transformer that maps sentences with similar *meaning* to nearby vectors. Vectors are normalized, so a dot product is the cosine similarity.
3. **Index** (`rag/index.py`): store the vectors in a FAISS `IndexFlatIP` (exact inner-product search), with a NumPy fallback.
4. **Retrieve**: embed the question and take the k most similar chunks.
5. **Generate** (`rag/generators.py`): send the numbered chunks to the LLM with instructions to answer *only* from them, cite `[n]`, and say "I don't know" otherwise. In extractive mode, it returns the sentences closest to the question instead, with their citation.
6. **Evaluate** (`eval/run_eval.py`): for each question, find the rank of the first chunk from the correct document. Hit@k is the share of questions where that rank is ≤ k. MRR is the mean of 1/rank.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

streamlit run app.py                                         # web app
python cli.py "How do I fix an overconfident neural network?"  # terminal
python -m eval.run_eval                                      # reproduce the table
pytest                                                       # tests
```

The first run downloads the MiniLM model (~90 MB).

**Pick how answers are written:** `--generator auto` (the default) uses Claude if `ANTHROPIC_API_KEY` is set, then a local [Ollama](https://ollama.com) model if one is running, and otherwise extractive mode. You can force one with `--generator extractive|ollama|anthropic`. The model names come from `ANTHROPIC_MODEL` / `OLLAMA_MODEL`.

## Limitations and next steps

- Extractive mode, used in the live demo, only quotes sentences. It can miss the point of a broad question (e.g. "What is RAG and why use it?") or add a sentence that is only loosely related. An LLM writes complete answers.
- The question set is small. A larger set, and checking whether answers stick to the sources (faithfulness), would make the evaluation stronger.
- Next: hybrid BM25 + embedding search, a reranker (cross-encoder), and a persistent vector database (Chroma or pgvector) for large document sets.

## Project layout

```
rag/          ingest, embedders, index, generators, pipeline
eval/         questions.json, run_eval.py, results.md
data/sample_docs/   six short ML notes used for the demo and evaluation
app.py        Streamlit UI      cli.py   command line
tests/        pytest unit tests
```

Author: Sk Abu Sayeed · [LinkedIn](https://www.linkedin.com/in/sk-abu-sayeed-153753374) · [GitHub](https://github.com/sadik11-maker)
