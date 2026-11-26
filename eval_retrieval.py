
import json
from pathlib import Path

import numpy as np

from bayyina.bm25 import BM25Index
from bayyina.chunking import chunk_text
from bayyina.embedder import HashingEmbedder
from bayyina.hybrid import HybridRetriever

BASE_DIR = Path(__file__).resolve().parent
CONTRACTS_DIR = BASE_DIR / "data" / "contracts"
QUERIES_FILE = BASE_DIR / "data" / "queries.jsonl"

# Load and chunk all contracts
all_chunks = []

for path in sorted(CONTRACTS_DIR.glob("*.txt")):
    doc_id = path.stem
    document = path.read_text(encoding="utf-8")
    chunks = chunk_text(doc_id, document, max_chars=500, overlap=50)
    all_chunks.extend(chunks)

# Load evaluation queries
queries = [
    json.loads(line)
    for line in QUERIES_FILE.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

# Initialize retrieval components
embedder = HashingEmbedder()
bm25 = BM25Index()
bm25.add(all_chunks)

hybrid = HybridRetriever(all_chunks, embedder)

# Precompute dense embeddings
chunk_embeddings = embedder.embed([chunk.text for chunk in all_chunks])
chunk_ids = [chunk.chunk_id for chunk in all_chunks]


def is_relevant(chunk, relevant_ranges):
    for relevant in relevant_ranges:
        overlaps = (
            chunk.doc_id == relevant["doc_id"]
            and chunk.start < relevant["end"]
            and chunk.end > relevant["start"]
        )
        if overlaps:
            return True
    return False


def evaluate_ranking(ranked_ids, relevant_ranges):
    chunk_map = {chunk.chunk_id: chunk for chunk in all_chunks}

    for chunk_id in ranked_ids[:3]:
        chunk = chunk_map[chunk_id]
        if is_relevant(chunk, relevant_ranges):
            return True

    return False


results = {
    "BM25": [],
    "Dense": [],
    "Hybrid": [],
}

for query_data in queries:
    query = query_data["query"]
    relevant = query_data["relevant"]

    # BM25
    bm25_results = bm25.search(query, top_k=3)
    bm25_ids = [chunk_id for chunk_id, score in bm25_results]

    # Dense retrieval
    query_embedding = embedder.embed([query])[0]
    similarities = chunk_embeddings @ query_embedding

    dense_indices = sorted(
        range(len(all_chunks)),
        key=lambda i: (-float(similarities[i]), chunk_ids[i])
    )[:3]

    dense_ids = [chunk_ids[i] for i in dense_indices]

    # Hybrid retrieval
    hybrid_results = hybrid.search(query, top_k=3, candidates=50)
    hybrid_ids = [hit.chunk_id for hit in hybrid_results]

    results["BM25"].append(evaluate_ranking(bm25_ids, relevant))
    results["Dense"].append(evaluate_ranking(dense_ids, relevant))
    results["Hybrid"].append(evaluate_ranking(hybrid_ids, relevant))

    print(f"\n{query_data['qid']}:")
    print(f"  BM25:  {'HIT' if results['BM25'][-1] else 'MISS'}")
    print(f"  Dense: {'HIT' if results['Dense'][-1] else 'MISS'}")
    print(f"  Hybrid:{'HIT' if results['Hybrid'][-1] else 'MISS'}")


# Final Recall@3
print("\n========== RECALL@3 ==========")

for method, hits in results.items():
    recall = sum(hits) / len(queries)
    print(f"{method}: {sum(hits)}/{len(queries)} = {recall:.2%}")

print("==============================")
