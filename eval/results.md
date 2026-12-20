# Retrieval evaluation

24 paraphrased questions over 6 documents (18 chunks). A hit means a chunk from the correct document was retrieved.

| Embedder | Hit@1 | Hit@3 | MRR | ms / query |
|---|---|---|---|---|
| tfidf | 0.88 | 0.92 | 0.896 | 2.3 |
| all-MiniLM-L6-v2 | 0.92 | 1.00 | 0.951 | 36.5 |

## Top-1 misses: tfidf

- "How does switching off random neurons during training help?": expected `overfitting.md`, got `evaluation_metrics.md`
- "What does it mean if a screening test misses few sick people?": expected `evaluation_metrics.md`, got `calibration.md`
- "How can I see which part of an X-ray the model looked at?": expected `cnn_and_transfer_learning.md`, got `rag_and_llms.md`

## Top-1 misses: all-MiniLM-L6-v2

- "What trick lets very deep networks train by letting gradients skip layers?": expected `cnn_and_transfer_learning.md`, got `overfitting.md`
- "Why split documents into overlapping pieces?": expected `rag_and_llms.md`, got `cross_validation.md`
