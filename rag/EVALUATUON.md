# Evaluation

## Test Setup

Dataset: 21 Cartoon Network show documents

Retrieval Method: SentenceTransformers semantic search

Embedding Model: all-MiniLM-L6-v2

Answer Modes:
- Extractive
- LLM (optional)

Confidence Threshold: 0.35

---

## Test Queries

| Query | Expected Source | Retrieved Source | Similarity Score | Result |
|---------|---------|---------|---------|---------|
| Who is Ben Tennyson? | Ben 10 | Ben 10 | 0.63 | Correct |
| What is the Omnitrix? | Ben 10 | Ben 10 | 0.61 | Correct |
| Who are the Powerpuff Girls? | The Powerpuff Girls | The Powerpuff Girls | 0.67 | Correct |
| What is Courage afraid of? | Courage the Cowardly Dog | Courage the Cowardly Dog | 0.58 | Correct |
| Who lives in Townsville? | The Powerpuff Girls | The Powerpuff Girls | 0.55 | Correct |
| What is Samurai Jack's mission? | Samurai Jack | Samurai Jack | 0.60 | Correct |
| Who is Dexter? | Dexter's Laboratory | Dexter's Laboratory | 0.62 | Correct |
| What is Adventure Time about? | Adventure Time | Adventure Time | 0.57 | Correct |
| Who is Finn? | Adventure Time | Adventure Time | 0.59 | Correct |
| What is Generator Rex? | (not in corpus) | Chowder | 0.30 | Correctly refused (below 0.35 threshold) |

---

## Strengths

- Semantic retrieval successfully finds relevant documents even when the exact wording of the query differs from the source text.
- Extractive mode provides fast responses without requiring an API key.
- The confidence threshold prevents answers from being generated when retrieval quality is too low.
- Source information is displayed alongside answers for transparency.
- Out-of-corpus questions (e.g. "What is Generator Rex?", a show not in this dataset) correctly fall below the confidence threshold and trigger a refusal instead of a hallucinated answer.

---

## Weaknesses

- Retrieval quality depends heavily on document content and chunk quality.
- Some Wikipedia citation fragments may remain after preprocessing.
- Similarity threshold (0.35) was chosen empirically and was not formally optimized.
- Very short or ambiguous questions may retrieve less relevant chunks.

---

## Known Limitations

- The system uses an in-memory vector index and does not persist embeddings to a database.
- The dataset is limited to Cartoon Network documents included in the project.
- Retrieval evaluation was performed on a small set of manually selected test queries.
- Chunk cleaning relies on heuristic rules and may not remove every citation artifact.

---

## Conclusion

The system successfully demonstrates a Retrieval-Augmented Generation (RAG) pipeline using document ingestion, semantic retrieval, and answer generation. Most test queries returned relevant results with similarity scores above the confidence threshold. The project meets the objective of providing grounded answers based on the indexed Cartoon Network knowledge base.