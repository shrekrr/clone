"""
retrieval/vector_store.py — FAISS wrapper for semantic search.

Embedding model: sentence-transformers/all-MiniLM-L6-v2  (384-dim, L2)
This matches the upstream faiss_index.py written by the embeddings team.

The store is loaded once at pipeline startup; search() is called per question.
"""
from __future__ import annotations

import os
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import SIMILARITY_THRESHOLD, TOP_K
from src.retrieval.metadata_store import MetadataStore
from src.types import Chunk

# Embedding model — must match what upstream used to build the index.
_EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
_EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "384"))

# Module-level singleton so the model is loaded only once per process.
_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(_EMBEDDING_MODEL_NAME)
    return _model


class VectorStore:
    """
    Wraps a FAISS index and provides similarity search over the chunk corpus.

    Usage
    -----
    vs = VectorStore()
    vs.load("path/to/faiss.index", metadata_store)
    results = vs.search("What is the borrower's gross income?", k=5)
    # results: list of (Chunk, similarity_score) sorted descending
    """

    def __init__(self) -> None:
        self._index: faiss.Index | None = None
        self._chunk_ids: list[str] = []  # position i → chunk_id
        self._metadata_store: MetadataStore | None = None
        self._is_ip: bool = False        # True → IP metric (similarity = score), False → L2

    # ── Loading ───────────────────────────────────────────────────────────────

    def load(
        self,
        index_path: str | Path,
        metadata_store: MetadataStore,
        chunk_id_map_path: str | Path | None = None,
    ) -> None:
        """
        Load a FAISS index from disk.

        Parameters
        ----------
        index_path:
            Path to the .faiss file written by the embeddings team.
        metadata_store:
            Already-populated MetadataStore for chunk lookup.
        chunk_id_map_path:
            Optional path to a JSON file mapping FAISS row index → chunk_id.
            If omitted, we assume the FAISS rows are ordered the same as
            metadata_store.all_chunks() (insertion order).
        """
        self._index = faiss.read_index(str(index_path))
        self._metadata_store = metadata_store
        self._is_ip = isinstance(self._index, faiss.IndexFlatIP)

        if chunk_id_map_path and Path(chunk_id_map_path).exists():
            import json
            with open(chunk_id_map_path) as f:
                self._chunk_ids = json.load(f)
        else:
            # Fall back: assume FAISS rows match all_chunks() insertion order.
            self._chunk_ids = [c.chunk_id for c in metadata_store.all_chunks()]

    def load_from_embeddings(
        self,
        chunks: list[Chunk],
        metadata_store: MetadataStore,
    ) -> None:
        """
        Build a fresh in-memory FAISS index from a list of Chunk objects
        that already have their ``embedding`` field populated.

        Useful for testing or when upstream passes embeddings inline.
        """
        vecs = []
        ids = []
        for chunk in chunks:
            if chunk.embedding is None:
                continue
            emb = np.array(chunk.embedding, dtype="float32")
            vecs.append(emb)
            ids.append(chunk.chunk_id)

        if not vecs:
            raise ValueError("No chunks with embeddings provided.")

        matrix = np.vstack(vecs)
        dim = matrix.shape[1]
        self._index = faiss.IndexFlatL2(dim)
        self._index.add(matrix)
        self._chunk_ids = ids
        self._metadata_store = metadata_store
        self._is_ip = False

    # ── Search ────────────────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        k: int = TOP_K,
        doc_type_filter: str | None = None,
    ) -> list[tuple[Chunk, float]]:
        """
        Embed ``query`` and return the top-k most similar chunks.

        Parameters
        ----------
        query:
            The natural-language question.
        k:
            Number of candidates to retrieve from FAISS before filtering.
        doc_type_filter:
            If set, only chunks whose doc_type matches are returned.
            We over-retrieve (k * 4) from FAISS then post-filter to ensure
            we still get enough results after filtering.

        Returns
        -------
        List of (Chunk, similarity_score) pairs, sorted by score descending.
        Scores are in [0, 1] where 1.0 is identical.
        """
        if self._index is None or self._metadata_store is None:
            raise RuntimeError("VectorStore not loaded — call load() first.")

        # Embed the query
        model = _get_model()
        q_vec = model.encode([query], convert_to_numpy=True).astype("float32")

        # Over-retrieve when filtering to avoid empty results after post-filter
        search_k = k * 4 if doc_type_filter else k
        search_k = max(search_k, self._index.ntotal)  # cap at index size

        distances, indices = self._index.search(q_vec, search_k)
        distances = distances[0]
        indices = indices[0]

        results: list[tuple[Chunk, float]] = []
        for dist, idx in zip(distances, indices):
            if idx < 0 or idx >= len(self._chunk_ids):
                continue

            chunk_id = self._chunk_ids[idx]
            chunk = self._metadata_store.get_by_id(chunk_id)
            if chunk is None:
                continue

            if doc_type_filter and chunk.doc_type != doc_type_filter:
                continue

            # Convert distance → similarity in [0, 1]
            score = _distance_to_similarity(float(dist), self._is_ip)
            results.append((chunk, score))

            if len(results) >= k:
                break

        # Sort descending by similarity (highest first)
        results.sort(key=lambda x: x[1], reverse=True)
        return results

    def is_loaded(self) -> bool:
        return self._index is not None

    def __repr__(self) -> str:
        n = self._index.ntotal if self._index else 0
        return f"VectorStore(vectors={n}, model={_EMBEDDING_MODEL_NAME})"


# ── Helpers ───────────────────────────────────────────────────────────────────

def _distance_to_similarity(distance: float, is_ip: bool) -> float:
    """
    Convert a raw FAISS distance to a similarity score in [0, 1].

    - IP index:  score is already the dot product; on unit vectors this equals cosine similarity.
    - L2 index:  convert via  1 / (1 + distance)  so smaller L2 → higher similarity.
    """
    if is_ip:
        # Clamp to [0, 1] in case of floating-point overshoot
        return float(min(max(distance, 0.0), 1.0))
    else:
        return 1.0 / (1.0 + distance)
