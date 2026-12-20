"""Ask questions about a folder of documents from the terminal.

Examples:
    python cli.py "How do I fix an overconfident model?"
    python cli.py --docs path/to/my_pdfs --embedder tfidf "What is the refund policy?"
"""
import argparse

from rag import RAGPipeline


def main() -> None:
    p = argparse.ArgumentParser(description="RAG document Q&A")
    p.add_argument("question")
    p.add_argument("--docs", default="data/sample_docs")
    p.add_argument("--embedder", default="minilm", help="minilm | tfidf | any sentence-transformers model")
    p.add_argument("--generator", default="auto", help="auto | extractive | ollama | anthropic")
    p.add_argument("-k", type=int, default=3)
    a = p.parse_args()

    ans = RAGPipeline(a.docs, a.embedder, a.generator).ask(a.question, a.k)
    print(f"\n{ans.answer}\n\n(answered by: {ans.generator})\nSources:")
    for s in ans.sources:
        print(f"  [{s.rank}] {s.source}  (similarity {s.score:.2f})")


if __name__ == "__main__":
    main()
