"""Retrieval evaluation: hit rate @1/@3 and MRR, keyword (TF-IDF) vs semantic (MiniLM).

Run:  python -m eval.run_eval
Writes eval/results.md.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from rag import RAGPipeline

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "data" / "sample_docs"
QUESTIONS = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))
K = 5


def evaluate(embedder: str) -> dict:
    pipe = RAGPipeline(DOCS, embedder=embedder, generator="extractive")
    hit1 = hit3 = 0
    rr = 0.0
    misses = []
    start = time.perf_counter()
    for item in QUESTIONS:
        ranked = [s.source for s in pipe.retrieve(item["q"], k=K)]
        rank = ranked.index(item["source"]) + 1 if item["source"] in ranked else None
        hit1 += rank == 1
        hit3 += rank is not None and rank <= 3
        rr += 1 / rank if rank else 0.0
        if rank != 1:
            misses.append((item["q"], item["source"], ranked[0]))
    ms = (time.perf_counter() - start) * 1000 / len(QUESTIONS)
    n = len(QUESTIONS)
    return {"embedder": pipe.embedder.name, "chunks": len(pipe.chunks), "hit@1": hit1 / n,
            "hit@3": hit3 / n, "mrr": rr / n, "ms_per_query": ms, "misses": misses}


def main() -> None:
    results = [evaluate("tfidf"), evaluate("minilm")]
    lines = [
        "# Retrieval evaluation",
        "",
        f"{len(QUESTIONS)} paraphrased questions over {len(list(DOCS.glob('*.md')))} documents "
        f"({results[0]['chunks']} chunks). A hit means a chunk from the correct document was retrieved.",
        "",
        "| Embedder | Hit@1 | Hit@3 | MRR | ms / query |",
        "|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(f"| {r['embedder']} | {r['hit@1']:.2f} | {r['hit@3']:.2f} | {r['mrr']:.3f} | {r['ms_per_query']:.1f} |")
    for r in results:
        lines += ["", f"## Top-1 misses: {r['embedder']}", ""]
        lines += [f"- \"{q}\": expected `{exp}`, got `{got}`" for q, exp, got in r["misses"]] or ["- none"]
    out = "\n".join(lines) + "\n"
    (ROOT / "eval" / "results.md").write_text(out, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
