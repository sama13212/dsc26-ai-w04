
# Retrieval Evaluation

## Evaluation Setup

- Dataset: 8 contract documents.
- Queries: 12 public evaluation queries.
- Chunking: max_chars=500, overlap=50.
- Embedding model: HashingEmbedder.
- Metric: Recall@3.

A query is counted as a hit if at least one of the top 3 retrieved chunks overlaps the relevant document range and belongs to the relevant document.

## Results

| Retrieval Method | Hits | Recall@3 |
|---|---:|---:|
| BM25 | 11/12 | 91.67% |
| Dense | 11/12 | 91.67% |
| Hybrid (BM25 + Dense + RRF) | 11/12 | 91.67% |

## Analysis

All three retrieval methods achieved the same Recall@3 score.

The hybrid approach did not improve recall over BM25 or dense retrieval on this evaluation set. All methods missed the same query (q12), suggesting that the relevant agency agreement clause was not retrieved within the top 3 results.

The results show that combining lexical and character n-gram retrieval did not provide an additional recall benefit on these 12 queries.
