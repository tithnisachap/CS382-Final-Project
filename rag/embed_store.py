"""
Vector store: embeds chunks with Sentence Transformers and retrieves the
most semantically similar ones to a query via cosine similarity.
"""

import os
from typing import List, Optional, Tuple

# The model is already cached locally after the first run, so skip the
# Hugging Face Hub network round-trip (version/metadata check) on every
# subsequent load — that check alone can add several seconds.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
from sentence_transformers import SentenceTransformer

from .ingest import Chunk

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


class VectorStore:
    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME):
        self.model_name = model_name
        print(f"Loading embedding model '{model_name}'...")
        self.model = SentenceTransformer(model_name)
        self.embeddings: Optional[np.ndarray] = None
        self.chunks: List[Chunk] = []

    def build(self, chunks: List[Chunk]) -> None:
        """Embed every chunk once and cache the resulting matrix."""
        if not chunks:
            raise ValueError("No chunks to index — check that documents loaded correctly.")

        self.chunks = chunks
        texts = [c.text for c in chunks]

        # normalize_embeddings=True makes every vector unit-length, so cosine
        # similarity between two embeddings reduces to a plain dot product —
        # that's what query() relies on below.
        self.embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

    def add_chunks(self, new_chunks: List[Chunk]) -> None:
        """Embed and append additional chunks to an already-built index, e.g.
        documents uploaded at runtime through the interface."""
        if not new_chunks:
            return

        texts = [c.text for c in new_chunks]
        new_embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        self.chunks.extend(new_chunks)
        self.embeddings = (
            new_embeddings if self.embeddings is None
            else np.vstack([self.embeddings, new_embeddings])
        )

    def query(self, query_text: str, top_k: int = 3) -> List[Tuple[Chunk, float]]:
        """Return the top-k chunks most semantically similar to `query_text`,
        ranked by cosine similarity (highest first)."""
        if self.embeddings is None:
            raise RuntimeError("VectorStore.build() must be called before query().")

        top_k = min(top_k, len(self.chunks))
        if top_k <= 0:
            return []

        query_embedding = self.model.encode(
            query_text,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        scores = self.embeddings @ query_embedding

        # argpartition finds the top-k boundary in O(n) instead of fully
        # sorting all n chunks; only those k then need to be ordered.
        top_idx = np.argpartition(scores, -top_k)[-top_k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]

        return [(self.chunks[i], float(scores[i])) for i in top_idx]

    def stats(self) -> dict:
        """Basic index stats for a debugging/evaluation panel."""
        return {
            "model_name": self.model_name,
            "num_chunks": len(self.chunks),
            "embedding_dim": int(self.embeddings.shape[1]) if self.embeddings is not None else 0,
        }
