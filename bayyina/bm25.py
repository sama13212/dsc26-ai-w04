
"""BM25 ranking implemented from scratch."""
from __future__ import annotations

import math
from collections import Counter

from bayyina.normalize import tokenize


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.chunks = {}
        self.term_frequencies = {}
        self.doc_lengths = {}
        self.document_frequencies = Counter()
        self.total_length = 0

    def add(self, chunks: list) -> None:
        for chunk in chunks:
            chunk_id = chunk.chunk_id
            tokens = tokenize(chunk.text)
            frequencies = Counter(tokens)

            self.chunks[chunk_id] = chunk
            self.term_frequencies[chunk_id] = frequencies
            self.doc_lengths[chunk_id] = len(tokens)

            self.total_length += len(tokens)

            for term in frequencies:
                self.document_frequencies[term] += 1

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        query_terms = set(tokenize(query))

        if not query_terms or not self.chunks or top_k <= 0:
            return []

        n = len(self.chunks)
        avgdl = self.total_length / n if n else 0

        if avgdl == 0:
            return []

        scores = []

        for chunk_id, frequencies in self.term_frequencies.items():
            dl = self.doc_lengths[chunk_id]
            score = 0.0

            for term in query_terms:
                tf = frequencies.get(term, 0)

                if tf == 0:
                    continue

                df = self.document_frequencies[term]

                idf = math.log(
                    1 + (n - df + 0.5) / (df + 0.5)
                )

                numerator = tf * (self.k1 + 1)

                denominator = tf + self.k1 * (
                    1 - self.b + self.b * dl / avgdl
                )

                score += idf * numerator / denominator

            if score > 0:
                scores.append((chunk_id, score))

        scores.sort(key=lambda item: (-item[1], item[0]))

        return scores[:top_k]
