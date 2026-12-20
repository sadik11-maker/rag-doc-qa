# Retrieval-augmented generation (RAG)

A large language model (LLM) only knows what was in its training data, and it can state wrong facts confidently (hallucination). **Retrieval-augmented generation** gives the model relevant passages from your own documents at question time, and asks it to answer from them.

A basic RAG pipeline:

1. **Ingest.** Load documents (Markdown, text, PDF) and split them into chunks, typically a few hundred words with some overlap so that sentences at a boundary are not lost.
2. **Embed.** Turn each chunk into a vector with an embedding model, such as a sentence-transformer. Texts with similar meaning get vectors that point in similar directions.
3. **Index.** Store the vectors in a vector index or vector database (FAISS, Chroma, pgvector, and others) for fast nearest-neighbour search.
4. **Retrieve.** Embed the question and fetch the top-k most similar chunks, usually by cosine similarity.
5. **Generate.** Put the retrieved chunks into the prompt and ask the LLM to answer only from them, citing which chunk each claim comes from.

**Evaluating RAG.** Measure retrieval and generation separately. For retrieval, build a set of questions with the passage that answers each one, then compute hit rate at k (is the right passage in the top k?) and mean reciprocal rank (MRR). For generation, check faithfulness (is every claim supported by the context?) and answer relevance.

**Keyword vs semantic search.** Keyword methods such as TF-IDF or BM25 match exact words and are strong on names and codes. Embedding search matches meaning and handles paraphrases. Hybrid search combines both.

**Context window.** The maximum number of tokens an LLM can read at once. Retrieval keeps prompts small and cheaper than pasting whole documents.
