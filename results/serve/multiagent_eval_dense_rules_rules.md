# Multi-agent evaluation (dense_rules_rules: retriever / agent policy / router)

97 tasks, reading budget 16,000 tokens, concurrency 8, every call over real HTTP (A2A JSON-RPC between orchestrator and agents, MCP Streamable HTTP for tools).

| System | Recall of required docs | All required found | Gain vs single agent (95% CI) | Latency P50 / P99 per case | Cases per minute |
| --- | --- | --- | --- | --- | --- |
| Single-shot retrieval (no agent) | 0.576 | 14% | -0.016 (-0.049 to +0.015) | - | - |
| Single generalist agent | 0.592 | 14% | - | 2,122 / 2,694 ms | 217 |
| Multi-agent: orchestrator + specialists | 0.589 | 13% | -0.003 (-0.034 to +0.029) | 4,181 / 5,023 ms | 112 |
| Multi-agent, perfect routing (upper bound) | 0.715 | 22% | +0.123 (+0.085 to +0.162) | 2,709 / 4,795 ms | 153 |

**Routing** (specialists the case needs, from the answer key): recall 0.87, precision 0.71, exact set 27%; 1.96 agents called per case vs 1.64 needed.
**Parallel calls:** the specialists' combined work took 1.80x longer than the parallel wait.
**MCP parity:** 497 of 497 searches, listings and reads identical to direct calls.
**A2A parity:** 97 of 97 cases give exactly the in-process agents' reading list.
**Bad input:** 9 of 9 malformed tool calls returned an error naming the problem.

| MCP tool | P50 | P95 | P99 | Calls |
| --- | --- | --- | --- | --- |
| search_policies | 1169.3 ms | 2072.3 ms | 2512.8 ms | 830 |
| list_products | 21.6 ms | 104.3 ms | 156.8 ms | 446 |
| read_documents | 15.7 ms | 76.8 ms | 131.6 ms | 1,561 |

Agent discovery (5 agent cards over HTTP): 263 ms.
