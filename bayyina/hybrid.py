
"""Hybrid retrieval using BM25, dense embeddings and RRF."""
from __future__ import annotations

import numpy as np

from bayyina.bm25 import BM25Index
from bayyina.types import Chunk, Embedder, Hit, Reranker


def rrf(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Fuse ranked lists using Reciprocal Rank Fusion."""

    scores = {}

    for ranking in rankings:
        seen = set()

        for rank, chunk_id in enumerate(ranking, start=1):
            if chunk_id in seen:
                continue

            seen.add(chunk_id)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)

    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


class HybridRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        embedder: Embedder,
        *,
        k1: float = 1.5,
        b: float = 0.75,
        reranker: Reranker | None = None,
    ):
        self.chunks = chunks
        self.embedder = embedder
        self.reranker = reranker

        self.chunk_map = {
            chunk.chunk_id: chunk
            for chunk in chunks
        }

        self.bm25 = BM25Index(k1=k1, b=b)
        self.bm25.add(chunks)

        if chunks:
            self.embeddings = np.asarray(
                embedder.embed([chunk.text for chunk in chunks])
            )
        else:
            self.embeddings = np.empty((0, 0))

    def search(
        self,
        query: str,
        top_k: int = 5,
        candidates: int = 50,
    ) -> list[Hit]:

        if not query or not query.strip() or top_k <= 0 or candidates <= 0:
            return []

        if not self.chunks:
            return []

        # 1. BM25 retrieval
        bm25_results = self.bm25.search(query, top_k=candidates)
        bm25_ids = [chunk_id for chunk_id, score in bm25_results]

        # 2. Dense retrieval
        query_embedding = np.asarray(
            self.embedder.embed([query])
        )

        similarities = self.embeddings @ query_embedding[0]

        dense_indices = sorted(
            range(len(self.chunks)),
            key=lambda i: (
                -float(similarities[i]),
                self.chunks[i].chunk_id,
            ),
        )[:candidates]

        dense_ids = [
            self.chunks[i].chunk_id
            for i in dense_indices
        ]

        # 3. Reciprocal Rank Fusion
        fused = rrf([bm25_ids, dense_ids])[:candidates]

        hits = [
            Hit(
                chunk_id=chunk_id,
                doc_id=self.chunk_map[chunk_id].doc_id,
                start=self.chunk_map[chunk_id].start,
                end=self.chunk_map[chunk_id].end,
                text=self.chunk_map[chunk_id].text,
                score=score,
            )
            for chunk_id, score in fused
        ]

        # 4. Optional reranking
        if self.reranker is not None and hits:
            rerank_scores = self.reranker(query, hits)

            hits = [
                Hit(
                    chunk_id=hit.chunk_id,
                    doc_id=hit.doc_id,
                    start=hit.start,
                    end=hit.end,
                    text=hit.text,
                    score=float(score),
                )
                for hit, score in zip(hits, rerank_scores)
            ]

            hits.sort(
                key=lambda hit: (-hit.score, hit.chunk_id)
            )

        return hits[:top_k]
