# Multi-agent evaluation (bm25_rules_rules: retriever / agent policy / router)

97 tasks, reading budget 16,000 tokens, concurrency 8, every call over real HTTP (A2A JSON-RPC between orchestrator and agents, MCP Streamable HTTP for tools).

| System | Recall of required docs | All required found | Gain vs single agent (95% CI) | Latency P50 / P99 per case | Cases per minute |
| --- | --- | --- | --- | --- | --- |
| Single-shot retrieval (no agent) | 0.239 | 6% | -0.082 (-0.125 to -0.047) | - | - |
| Single generalist agent | 0.321 | 8% | - | 2,073 / 5,012 ms | 198 |
| Multi-agent: orchestrator + specialists | 0.255 | 5% | -0.067 (-0.105 to -0.032) | 5,192 / 10,995 ms | 81 |
| Multi-agent, perfect routing (upper bound) | 0.460 | 11% | +0.139 (+0.099 to +0.179) | 3,220 / 8,431 ms | 135 |

**Routing** (specialists the case needs, from the answer key): recall 0.93, precision 0.56, exact set 9%; 2.69 agents called per case vs 1.64 needed.
**Parallel calls:** the specialists' combined work took 2.46x longer than the parallel wait.
**MCP parity:** 497 of 497 searches, listings and reads identical to direct calls.
**A2A parity:** 97 of 97 cases give exactly the in-process agents' reading list.
**Bad input:** 9 of 9 malformed tool calls returned an error naming the problem.

| MCP tool | P50 | P95 | P99 | Calls |
| --- | --- | --- | --- | --- |
| search_policies | 1485.5 ms | 3641.2 ms | 4552.7 ms | 904 |
| list_products | 22.9 ms | 51.9 ms | 87.6 ms | 517 |
| read_documents | 20.8 ms | 48.7 ms | 63.4 ms | 1,359 |

Agent discovery (5 agent cards over HTTP): 100 ms.
