# Multi-search strategies (dense retrieval, no LLM)

Reading list per task, scored against the benchmark's required documents. 'Within Nk' = the agent reads down the list until N tokens of policy text are spent.

| Strategy | Recall@10 | Recall within 4k / 8k / 16k tokens | All required docs within 4k / 8k / 16k |
| --- | --- | --- | --- |
| single | 0.370 | 0.31 / 0.41 / 0.56 | 6% / 8% / 13% |
| per_need | 0.243 | 0.17 / 0.32 / 0.49 | 3% / 6% / 8% |
| catalog | 0.344 | 0.29 / 0.43 / 0.58 | 7% / 9% / 14% |
| per_need+catalog | 0.218 | 0.17 / 0.30 / 0.50 | 3% / 6% / 11% |
