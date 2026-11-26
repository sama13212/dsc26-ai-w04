
# AI Usage

## Tools Used

AI assistance was used to:
- Understand the project requirements and implementation structure.
- Develop and review Arabic text normalization and tokenization.

## Debugging Example

During chunking implementation, the Chunk dataclass constructor required the field `chunk_id`, not `id`. This was corrected after checking the shared type definition and running the public tests.

The public test suite was rerun after the correction and all 5 tests passed.

## Evaluation Results

| Method | Recall@3 |
|---|---:|
| BM25 | 91.67% |
| Dense | 91.67% |
| Hybrid | 91.67% |

## Reflection

The hybrid approach did not outperform the individual retrieval methods on the current evaluation set because all three methods retrieved 11 out of 12 relevant queries. Combining BM25 and dense rankings did not recover the missed q12 result.
