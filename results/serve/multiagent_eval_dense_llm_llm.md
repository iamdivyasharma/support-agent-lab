# Multi-agent evaluation (dense_llm_llm: retriever / agent policy / router)

97 tasks, reading budget 16,000 tokens, concurrency 8, every call over real HTTP (A2A JSON-RPC between orchestrator and agents, MCP Streamable HTTP for tools).

| System | Recall of required docs | All required found | Gain vs single agent (95% CI) | Latency P50 / P99 per case | Cases per minute |
| --- | --- | --- | --- | --- | --- |
| Single-shot retrieval (no agent) | 0.576 | 14% | -0.081 (-0.113 to -0.050) | - | - |
| Single generalist agent | 0.657 | 14% | - | 5,300 / 13,475 ms | 80 |
| Multi-agent: orchestrator + specialists | 0.686 | 18% | +0.029 (+0.000 to +0.057) | 9,137 / 41,914 ms | 42 |
| Multi-agent, perfect routing (upper bound) | 0.762 | 28% | +0.105 (+0.070 to +0.143) | 6,740 / 35,622 ms | 55 |

**Routing** (specialists the case needs, from the answer key): recall 0.96, precision 0.73, exact set 40%; 2.10 agents called per case vs 1.64 needed.
**Parallel calls:** the specialists' combined work took 1.79x longer than the parallel wait.
**MCP parity:** 497 of 497 searches, listings and reads identical to direct calls.
**Bad input:** 9 of 9 malformed tool calls returned an error naming the problem.

| MCP tool | P50 | P95 | P99 | Calls |
| --- | --- | --- | --- | --- |
| search_policies | 146.0 ms | 862.7 ms | 1239.6 ms | 2,227 |
| list_products | 13.6 ms | 70.7 ms | 113.7 ms | 881 |
| read_documents | 7.9 ms | 22.9 ms | 50.1 ms | 2,247 |

Agent discovery (5 agent cards over HTTP): 184 ms.
