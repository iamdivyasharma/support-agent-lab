# LLM search loop vs the published baseline (97 tasks, same 16,000-token reading budget)

| System | Recall of required docs within 16k | All required docs within 16k | Docs read | Recall gain vs baseline (95% CI) | All-found wins/losses (McNemar p) |
| --- | --- | --- | --- | --- | --- |
| baseline: dense single-shot (published) | 0.562 | 13% | 31.9 | - | - |
| LLM search loop only | 0.383 | 5% | 9.3 | -0.179 (-0.237 to -0.124) | 0/8 (p=0.008) |
| LLM search loop + dense backfill | 0.663 | 13% | 33.3 | +0.101 (+0.069 to +0.132) | 2/2 (p=1.000) |

Verdict: LLM search loop only: does NOT beat the baseline; LLM search loop + dense backfill: BEATS the baseline (CI above 0)
