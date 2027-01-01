# Multi-agent evaluation (dense_llm_rules: retriever / agent policy / router)

97 tasks, reading budget 16,000 tokens, concurrency 8, every call over real HTTP (A2A JSON-RPC between orchestrator and agents, MCP Streamable HTTP for tools).

| System | Recall of required docs | All required found | Gain vs single agent (95% CI) | Latency P50 / P99 per case | Cases per minute |
| --- | --- | --- | --- | --- | --- |
| Single-shot retrieval (no agent) | 0.576 | 14% | -0.091 (-0.125 to -0.057) | - | - |
| Single generalist agent | 0.668 | 14% | - | 5,253 / 16,749 ms | 82 |
| Multi-agent: orchestrator + specialists | 0.650 | 18% | -0.017 (-0.051 to +0.017) | 8,200 / 37,469 ms | 47 |
| Multi-agent, perfect routing (upper bound) | 0.761 | 29% | +0.094 (+0.057 to +0.134) | 6,625 / 40,835 ms | 51 |

**Routing** (specialists the case needs, from the answer key): recall 0.87, precision 0.71, exact set 27%; 1.96 agents called per case vs 1.64 needed.
**Parallel calls:** the specialists' combined work took 1.68x longer than the parallel wait.
**MCP parity:** 497 of 497 searches, listings and reads identical to direct calls.
**Bad input:** 9 of 9 malformed tool calls returned an error naming the problem.

| MCP tool | P50 | P95 | P99 | Calls |
| --- | --- | --- | --- | --- |
| search_policies | 135.6 ms | 704.3 ms | 1000.5 ms | 2,149 |
| list_products | 12.9 ms | 52.1 ms | 72.3 ms | 805 |
| read_documents | 7.6 ms | 22.0 ms | 46.4 ms | 2,221 |

Agent discovery (5 agent cards over HTTP): 188 ms.
