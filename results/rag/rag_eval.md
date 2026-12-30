# Retrieval evaluation: tau-bench banking knowledge base

698 policy documents (about 305 tokens each). 97 customer tasks, each labelled by the benchmark with the documents it needs (9.8 on average). Query = the customer's situation from the task, simulator stage directions removed. Query modes: [full] the whole situation (~550 words, persona included); [request] only the sentences stating what the customer needs; [rewrite] an LLM writes 3 short search queries, fused with RRF.

| Retriever | Recall@5 | Recall@10 | Recall@20 | All needed docs in top 20 | nDCG@10 | MRR | ms/query |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bm25 [full] | 0.087 | 0.159 | 0.211 | 0.05 | 0.160 | 0.336 | 106 |
| bm25 [request] | 0.108 | 0.174 | 0.226 | 0.03 | 0.192 | 0.386 | 45 |
| bm25 [rewrite] | 0.091 | 0.144 | 0.229 | 0.03 | 0.172 | 0.334 | 3 |
| dense:Qwen3-Embedding-0.6B [full] | 0.280 | 0.370 | 0.468 | 0.09 | 0.469 | 0.870 | 109 |
| dense:Qwen3-Embedding-0.6B [request] | 0.257 | 0.319 | 0.435 | 0.07 | 0.408 | 0.744 | 51 |
| dense:Qwen3-Embedding-0.6B [rewrite] | 0.086 | 0.125 | 0.220 | 0.03 | 0.162 | 0.343 | 51 |
| hybrid(bm25+dense) [full] | 0.206 | 0.302 | 0.393 | 0.08 | 0.348 | 0.663 | 204 |
| hybrid(bm25+dense) [request] | 0.201 | 0.274 | 0.393 | 0.08 | 0.345 | 0.687 | 109 |
| hybrid(bm25+dense) [rewrite] | 0.093 | 0.151 | 0.240 | 0.03 | 0.191 | 0.356 | 48 |
| hybrid(bm25+dense)+rerank:bge-reranker-v2-m3 [full] | 0.147 | 0.238 | 0.361 | 0.04 | 0.273 | 0.473 | 2648 |
| hybrid(bm25+dense)+rerank:bge-reranker-v2-m3 [request] | 0.185 | 0.296 | 0.431 | 0.07 | 0.339 | 0.582 | 2160 |
| hybrid(bm25+dense)+rerank:bge-reranker-v2-m3 [rewrite] | 0.108 | 0.171 | 0.241 | 0.02 | 0.198 | 0.359 | 3266 |

## Context cost: tokens the agent reads before it has every required document

| Retriever | Median tokens | 90th percentile | Tasks fully covered within 4k / 8k / 16k / 32k tokens |
| --- | --- | --- | --- |
| bm25 [full] | 18,976 | 50,079 | 1% / 5% / 6% / 7% |
| bm25 [request] | 26,789 | 51,228 | 1% / 3% / 5% / 7% |
| bm25 [rewrite] | 15,061 | 31,724 | 1% / 3% / 7% / 10% |
| dense:Qwen3-Embedding-0.6B [full] | 26,292 | 39,685 | 6% / 8% / 13% / 24% |
| dense:Qwen3-Embedding-0.6B [request] | 19,111 | 39,952 | 5% / 6% / 9% / 21% |
| dense:Qwen3-Embedding-0.6B [rewrite] | 15,452 | 24,552 | 1% / 1% / 5% / 10% |
| hybrid(bm25+dense) [full] | 31,100 | 45,503 | 5% / 8% / 8% / 13% |
| hybrid(bm25+dense) [request] | 27,000 | 41,015 | 4% / 7% / 9% / 14% |
| hybrid(bm25+dense) [rewrite] | 16,304 | 23,316 | 2% / 3% / 5% / 10% |
| hybrid(bm25+dense)+rerank:bge-reranker-v2-m3 [full] | 16,646 | 25,213 | 2% / 3% / 6% / 12% |
| hybrid(bm25+dense)+rerank:bge-reranker-v2-m3 [request] | 5,913 | 27,291 | 5% / 7% / 7% / 12% |
| hybrid(bm25+dense)+rerank:bge-reranker-v2-m3 [rewrite] | 14,676 | 30,397 | 2% / 2% / 7% / 12% |
