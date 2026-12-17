# Experiment results (test set)

Generated 2026-12-15 10:01. Retrieval: 59 test queries with relevant documents; answers: 60 test queries. Answer accuracy is the automatic score (see the human review for the final system).

## R1/R2 Embedding model and index (dense alone / full system auto+rerank)

| Setting | Dense R@5 | Dense MRR | Dense ms | Auto+rerank R@5 | Auto+rerank MRR | Auto+rerank ms |
|---|---|---|---|---|---|---|
| bge-small, flat (default) | 0.7514 | 0.7622 | 620.4 | 0.9138 | 0.8524 | 300.8 |
| all-MiniLM-L6-v2, flat | 0.7401 | 0.7308 | 580.8 | 0.8969 | 0.8536 | 257.3 |
| bge-base, flat | 0.7754 | 0.7678 | 627.8 | 0.9138 | 0.8622 | 301.5 |
| bge-small, HNSW (approx.) | 0.7514 | 0.7623 | 633.8 | 0.9138 | 0.8524 | 301.7 |

## R3 Chunking (BM25 / dense / hybrid R@5 and MRR)

| Chunks | BM25 R@5 | BM25 MRR | Dense R@5 | Dense MRR | Hybrid R@5 | Hybrid MRR |
|---|---|---|---|---|---|---|
| 256 tokens, clause-aware | 0.7274 | 0.7182 | 0.7782 | 0.7867 | 0.8658 | 0.8028 |
| 512, clause-aware (default) | 0.7189 | 0.7145 | 0.7514 | 0.7622 | 0.8602 | 0.8046 |
| 1024, clause-aware | 0.7203 | 0.7362 | 0.7895 | 0.7462 | 0.8065 | 0.784 |
| 512, fixed windows | 0.7641 | 0.7244 | 0.7712 | 0.7499 | 0.8404 | 0.792 |

## R4 Retrieval depth and retrievers (main run)

| Mode | R@1 | R@3 | R@5 | R@10 | MRR | nDCG@10 | ms |
|---|---|---|---|---|---|---|---|
| bm25 | 0.6102 | 0.7147 | 0.7189 | 0.75 | 0.7145 | 0.7146 | 1.7 |
| dense | 0.6667 | 0.726 | 0.7514 | 0.7924 | 0.7622 | 0.7562 | 169.3 |
| graph | 0.5395 | 0.6808 | 0.7458 | 0.7514 | 0.661 | 0.6781 | 0.9 |
| hybrid | 0.6412 | 0.75 | 0.8743 | 0.8799 | 0.7771 | 0.7948 | 11.3 |
| auto | 0.6412 | 0.8164 | 0.8814 | 0.904 | 0.7901 | 0.812 | 14.6 |
| auto+rerank | 0.6497 | 0.8757 | 0.8983 | 0.9266 | 0.8106 | 0.8307 | 199.4 |

## A1-A3 Answers: model size, context length, ablations

| Run | Accuracy | Abstention P / R | False abst. | Citation prec. | Support | Total s/query |
|---|---|---|---|---|---|---|
| full system, qwen2.5:7b, 4096 ctx | 0.417 | 0.273 / 0.857 | 16 | 0.754 | 0.764 | 14.78 |
| qwen2.5:3b | 0.333 | 0.182 / 0.286 | 9 | 0.799 | 0.764 | 26.55 |
| qwen2.5:1.5b | 0.4 | 0.2 / 0.429 | 12 | 0.664 | 0.686 | 24.78 |
| 7b, 2048 ctx | 0.433 | 0.238 / 0.714 | 16 | 0.742 | 0.803 | 29.85 |
| without verification | 0.5 | 0.0 / 0.0 | 3 | 0.754 | None | 31.38 |
| without multi-step | 0.417 | 0.273 / 0.857 | 16 | 0.5 | 0.74 | 4.6 |
| without conflict detection | 0.417 | 0.286 / 0.857 | 15 | 0.748 | 0.81 | 28.64 |
