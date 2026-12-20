"""Streamlit UI. Run:  streamlit run app.py"""
import tempfile
from pathlib import Path

import streamlit as st

from rag import RAGPipeline

st.set_page_config(page_title="RAG document Q&A", page_icon="📚")
st.title("📚 Ask your documents")
st.caption("Retrieval-augmented generation with citations. Upload .md, .txt or .pdf files, or use the sample ML notes.")

with st.sidebar:
    embedder = st.selectbox("Retriever", ["minilm", "tfidf"], help="minilm = semantic embeddings, tfidf = keyword baseline")
    generator = st.selectbox("Answer generator", ["auto", "extractive", "ollama", "anthropic"],
                             help="auto uses Claude if ANTHROPIC_API_KEY is set, else a local Ollama model, else extractive (no LLM)")
    k = st.slider("Passages to retrieve", 1, 6, 3)
    uploads = st.file_uploader("Your documents", type=["md", "txt", "pdf"], accept_multiple_files=True)


@st.cache_resource(show_spinner="Indexing documents…")
def load_pipeline(docs_dir: str, embedder: str, generator: str, _key: tuple) -> RAGPipeline:
    return RAGPipeline(docs_dir, embedder=embedder, generator=generator)


if uploads:
    tmp = Path(tempfile.mkdtemp())
    for f in uploads:
        (tmp / f.name).write_bytes(f.getvalue())
    docs_dir, key = str(tmp), tuple(sorted((f.name, f.size) for f in uploads))
else:
    docs_dir, key = str(Path(__file__).parent / "data" / "sample_docs"), ("sample",)

pipe = load_pipeline(docs_dir, embedder, generator, key)
st.write(f"Indexed **{len(pipe.chunks)} chunks** · retriever `{pipe.embedder.name}` · index `{pipe.index.backend}` · generator `{pipe.generator.name}`")

question = st.text_input("Question", placeholder="e.g. How do I fix an overconfident neural network?")
if question:
    with st.spinner("Thinking…"):
        ans = pipe.ask(question, k)
    st.markdown(f"### Answer\n{ans.answer}")
    st.markdown("### Sources")
    for s in ans.sources:
        with st.expander(f"[{s.rank}] {s.source} · similarity {s.score:.2f}"):
            st.write(s.text)
