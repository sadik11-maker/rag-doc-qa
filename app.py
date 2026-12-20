"""Streamlit UI. Run:  streamlit run app.py"""
import os
import tempfile
from pathlib import Path

import streamlit as st

from rag import RAGPipeline
from rag.generators import OllamaGenerator
from rag.ingest import load_chunks

SAMPLE_DOCS = Path(__file__).parent / "data" / "sample_docs"
MAX_FILES = 5
MAX_CHUNKS = 400  # keeps indexing quick on a small free server

st.set_page_config(page_title="RAG document Q&A", page_icon="📚")


@st.cache_data(ttl=60, show_spinner=False)
def generator_options() -> list[str]:
    """Only offer the LLMs that can really answer on this machine."""
    options = ["auto", "extractive"]
    if OllamaGenerator().available():
        options.append("ollama")
    if os.getenv("ANTHROPIC_API_KEY"):
        options.append("anthropic")
    return options


@st.cache_resource(show_spinner="Indexing the sample notes…")
def sample_pipeline(embedder: str, generator: str) -> RAGPipeline:
    return RAGPipeline(SAMPLE_DOCS, embedder=embedder, generator=generator)


def upload_pipeline(uploads, embedder: str, generator: str) -> RAGPipeline:
    """Index uploaded files for this visitor only.

    The index lives in the visitor's session, not in the shared cache, and the
    temporary copies are deleted as soon as the text has been read.
    """
    key = (tuple(f.file_id for f in uploads), embedder, generator)
    if st.session_state.get("upload_key") != key:
        with tempfile.TemporaryDirectory() as tmp, st.spinner("Indexing your documents…"):
            for i, f in enumerate(uploads):
                folder = Path(tmp, str(i))  # own folder, so equal file names do not clash
                folder.mkdir()
                (folder / Path(f.name).name).write_bytes(f.getvalue())
            n = len(load_chunks(tmp))
            if n == 0:
                raise ValueError("No text found. Scanned PDFs need OCR first.")
            if n > MAX_CHUNKS:
                raise ValueError(f"Too much text for this demo ({n} passages, the limit is {MAX_CHUNKS}).")
            st.session_state.upload_pipe = RAGPipeline(tmp, embedder=embedder, generator=generator)
            st.session_state.upload_key = key
    return st.session_state.upload_pipe


st.title("📚 Ask your documents")
st.caption("Retrieval-augmented generation with citations. Upload .md, .txt or .pdf files, or use the sample ML notes.")

with st.sidebar:
    embedder = st.selectbox("Retriever", ["minilm", "tfidf"], help="minilm = semantic embeddings, tfidf = keyword baseline")
    generator = st.selectbox("Answer generator", generator_options(),
                             help="auto uses Claude if ANTHROPIC_API_KEY is set, else a local Ollama model, else extractive (no LLM)")
    k = st.slider("Passages to retrieve", 1, 6, 3)
    uploads = st.file_uploader("Your documents", type=["md", "txt", "pdf"], accept_multiple_files=True)
    st.caption("This is a public demo: please don't upload private or confidential files.")
    st.markdown("[Code and evaluation on GitHub](https://github.com/sadik11-maker/rag-doc-qa)")

if uploads:
    if len(uploads) > MAX_FILES:
        st.error(f"Please upload at most {MAX_FILES} files.")
        st.stop()
    try:
        pipe = upload_pipeline(uploads, embedder, generator)
    except ValueError as e:
        st.error(str(e))
        st.stop()
    except Exception:  # broken or password-protected PDF
        st.error("Could not read one of these files. Please try another one.")
        st.stop()
else:
    st.session_state.pop("upload_pipe", None)  # files removed: drop their index
    st.session_state.pop("upload_key", None)
    pipe = sample_pipeline(embedder, generator)

st.write(f"Indexed **{len(pipe.chunks)} chunks** · retriever `{pipe.embedder.name}` · index `{pipe.index.backend}` · generator `{pipe.generator.name}`")

question = st.text_input("Question", placeholder="e.g. How do I fix an overconfident neural network?", max_chars=500)
if question:
    with st.spinner("Thinking…"):
        ans = pipe.ask(question, k)
    st.markdown("### Answer")
    st.markdown(ans.answer)
    if pipe.generator.name == "extractive":
        st.caption("Extractive mode: these sentences are quoted from the documents, not written by an LLM.")
    st.markdown("### Sources")
    for s in ans.sources:
        with st.expander(f"[{s.rank}] {s.source} · similarity {s.score:.2f}"):
            st.write(s.text)
