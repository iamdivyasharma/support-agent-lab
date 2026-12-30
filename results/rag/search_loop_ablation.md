# Where the search loop's gain comes from (97 tasks, 16,000-token budget, dense backfill)

| Selection read first, then dense backfill | Recall within 16k | All required docs | Gain vs baseline (95% CI) | Gain vs LLM reads (95% CI) | All-found wins/losses vs baseline (McNemar p) |
| --- | --- | --- | --- | --- | --- |
| baseline: dense single-shot | 0.562 | 13% | - | -0.101 (-0.133 to -0.068) | - |
| rule catalog + backfill (no LLM) | 0.584 | 14% | +0.022 (-0.005 to +0.054) | -0.078 (-0.112 to -0.045) | 3/2 (p=1.000) |
| LLM categories + backfill | 0.648 | 15% | +0.086 (+0.046 to +0.129) | -0.014 (-0.044 to +0.017) | 4/2 (p=0.688) |
| LLM search hits + backfill | 0.586 | 11% | +0.024 (-0.006 to +0.056) | -0.076 (-0.104 to -0.048) | 0/2 (p=0.500) |
| LLM reads + backfill | 0.663 | 13% | +0.101 (+0.068 to +0.133) | - | 2/2 (p=1.000) |

Same tokens, no backfill: the LLM's reads alone reach recall 0.383; dense retrieval given the same tokens for each task (mean 3,671) reaches 0.279; difference +0.104 (95% CI +0.050 to +0.154).

Verdict: the LLM's reading choices are not clearly better than every simpler variant; the closest is 'LLM categories + backfill' (-0.014 (-0.044 to +0.017) vs LLM reads).
