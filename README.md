# support-agent-lab

**Can an AI support agent for a bank find the policies it needs, and does splitting it into specialist agents help?**
Measured on [τ³-bench](https://github.com/sierra-research/tau2-bench)'s banking domain: 698 policy and product
documents and 97 customer cases, each labelled with the documents it needs (about 10 per case).

**In plain words**

- **Finding the right documents is the hard part.** Plain dense retrieval finds 2.3x more of them than keyword
  search (BM25); adding hybrid search, a reranker or LLM query rewriting made it worse.
- **An LLM that searches step by step finds more:** recall 0.56 → 0.66 within the same reading budget, and most of
  that gain comes from the LLM choosing the right product categories.
- **Specialist agents help only if the router is good.** As a running multi-agent service (an MCP server for the
  documents, four A2A specialist agents, an orchestrator), an LLM router beat one agent (0.686 vs 0.657); perfect
  routing would reach 0.762. Routing, not the agents, is the lever.

![Recall of each system, by configuration](results/rag/figures/multiagent.png)

| Part | State |
| --- | --- |
| Retrieval evaluation: 5 retrievers, 97 cases | Done (Colab T4) |
| LLM search loop vs dense retrieval, with an ablation | Done (Kaggle 2x T4): +0.101 recall, 95% CI +0.069 to +0.132 |
| Multi-agent system on MCP + A2A, evaluated end to end | Done (Colab A100): results and parity checks below; tests in CI |
| End-to-end runner for full τ³-bench conversations (pass^k, GPU memory, cost per conversation) | Built and tested, not run at scale |

[DESIGN.md](DESIGN.md) holds the original system design (requirements, capacity plan, failure modes).

## Retrieval (RAG) evaluation

The agent answers from 698 policy documents, and each of the 97 tasks lists the documents it needs
(9.8 on average: the mean length of each task's `required_documents` list in tau2-bench at commit `9daa383`, Dec 18 2026; the τ-Knowledge paper reports 18.6 per task, so it counts differently or used an earlier task set). `scripts/rag_eval.py` uses those lists as labels to compare retrievers (BM25,
Qwen3-Embedding, hybrid RRF, cross-encoder reranking) and query styles (full situation, request only,
LLM-rewritten search queries), and measures how many tokens of context it takes before the agent has
every required policy. Runs on free Colab: `notebooks/colab_rag_eval.ipynb` (T4, fp16 models).

**Results** (97 tasks, labels from the benchmark; full table in [`results/rag/rag_eval.md`](results/rag/rag_eval.md)):

| Retriever (query = customer's situation) | Recall@10 | Recall@50 | MRR | All needed docs in top 20 | Tasks fully covered within 16k / 32k tokens | ms/query (T4) |
| --- | --- | --- | --- | --- | --- | --- |
| BM25 (keyword) | 0.159 | 0.373 | 0.336 | 5% | 6% / 7% | 106 |
| **Qwen3-Embedding-0.6B (dense)** | **0.370** | **0.676** | **0.870** | **9%** | **13% / 24%** | 109 |
| Hybrid BM25 + dense (RRF) | 0.302 | 0.576 | 0.663 | 8% | 8% / 13% | 204 |
| Hybrid + bge-reranker-v2-m3 | 0.238 | 0.576 | 0.473 | 4% | 6% / 12% | 2,648 |
| Dense + LLM-rewritten queries (Qwen2.5-3B) | 0.125 | 0.404 | 0.343 | 3% | 5% / 10% | 51 |

![Recall@10 and MRR by retriever](results/rag/figures/retrievers.png)

**What the numbers say**
- **Dense retrieval wins clearly:** 2.3x BM25's recall@10, and the first relevant policy is almost always at rank 1 (MRR 0.87).
- **The three "standard upgrades" each made it worse here, and each for a visible reason.** Hybrid fusion only helps
  when both retrievers are competent; BM25 is so weak on these long, conversational queries that RRF drags the dense
  ranking down. The reranker scores long customer stories against policies with a model trained on short questions,
  and it is 25x slower. LLM query rewriting with a 3B model produced generic queries ("bank policies product details")
  that dropped the specifics the documents differ on. None of them should ship without this kind of check.
- **Single-shot retrieval cannot give the agent what it needs.** Tasks need 9.8 documents on average; even the best
  retriever has all of them in its top 20 for only 9% of tasks, and covering every required policy fits in 16k tokens
  for 13% of tasks (32k: 24%). This matches the agent baseline, where conversations overflowed a 16k context: the agent
  has to search iteratively per sub-question (a product catalogue lookup for "which card", then the specific policy),
  not stuff one big retrieval into the prompt.
- **Multi-search without an LLM does not close the gap** ([`results/rag/strategies.md`](results/rag/strategies.md),
  `scripts/search_strategies.py`). A "list products in this category" catalogue tool helps a little (recall within an
  8k-token budget 0.41 -> 0.43, all required docs within 16k 13% -> 14%). Splitting the request into one search per
  stated need hurts (0.41 -> 0.32): single sentences lose the context that makes the query specific. So the missing
  coverage is not a ranking problem a cheap rule can fix; the agent has to decide *what* to look up next (fees,
  eligibility, a specific product) from what it has already read. That is the next experiment, below.
- **Design decision this supports:** dense retrieval as the agent's search tool, multiple targeted searches per
  conversation, and a structured product table for comparison questions, evaluated with all-documents-found, not only
  recall.

### LLM-driven search loop

A small LLM (Qwen3-4B-Instruct-2507) gets the customer's request and three tools (`search`, `list_products`, `read`),
and decides what to look up and which documents to read, up to the same 16,000-token reading budget
(`src/agentlab/rag/search_loop.py`, `scripts/llm_search_loop.py`, notebook `notebooks/kaggle_search_loop_vs_baseline.ipynb`).
It is scored on the documents it read, against the same answer key, and compared per task with the published baseline
(paired bootstrap for recall, exact McNemar test for all-required-found). Full tables:
[`results/rag/search_loop_vs_baseline.md`](results/rag/search_loop_vs_baseline.md), traces in `results/rag/search_loop_traces.json`.

| System (97 tasks, 16k-token budget) | Recall of required docs | All required docs | Docs read | Recall gain vs baseline (95% CI) |
| --- | --- | --- | --- | --- |
| Baseline: dense single-shot | 0.562 | 13% | 31.9 | - |
| LLM search loop only | 0.383 | 5% | 9.3 | -0.179 (-0.237 to -0.124) |
| **LLM search loop, then dense backfill** | **0.663** | **13%** | 33.3 | **+0.101 (+0.069 to +0.132)** |

![Recall gain over the dense baseline for the search loop and each ablation, with 95% CIs](results/rag/figures/search_loop_gain.png)

- **The combination beats the baseline on recall** (+0.101, an 18% relative gain, interval clear of zero): the
  agent's chosen documents go first, and dense retrieval fills the rest of the budget.
- **On its own the loop loses**: it chooses well but stops early, reading 3,671 of 16,000 tokens. A first version
  read 1,522 tokens on a 5-task check; telling the agent its budget, pushing back once on an early `done` and allowing
  16 steps raised that, but every task still ended with the agent's own `done`.
- **All-required-found did not move** (13%, 2 wins and 2 losses). The hardest metric still needs other fixes.
- **Cost:** 43.9 minutes for 97 tasks on Kaggle's 2x T4 (model split across both), about 27 seconds of 4B-model
  compute per task, against milliseconds for dense retrieval alone.
- **Where the gain comes from (ablation, [`results/rag/search_loop_ablation.md`](results/rag/search_loop_ablation.md)).**
  `scripts/search_loop_ablation.py` replays the saved traces with each LLM decision removed in turn, same budget and
  dense backfill:

  | Read first, then dense backfill | Recall | Gain vs baseline (95% CI) | Gain vs the LLM's reads (95% CI) |
  | --- | --- | --- | --- |
  | Nothing (baseline) | 0.562 | - | -0.101 (-0.133 to -0.068) |
  | Product overviews, category guessed by rules from the dense ranking | 0.584 | +0.022 (-0.005 to +0.054) | -0.078 (-0.112 to -0.045) |
  | Top results of the LLM's own search queries | 0.586 | +0.024 (-0.006 to +0.056) | -0.076 (-0.104 to -0.048) |
  | Product overviews of the categories the LLM chose | 0.648 | +0.086 (+0.046 to +0.129) | -0.014 (-0.044 to +0.017) |
  | The documents the LLM chose to read | 0.663 | +0.101 (+0.068 to +0.133) | - |

  Most of the gain comes from one LLM decision: **which product categories the customer's case involves**. Reading
  those categories' overviews gives 0.648, about 85% of the full gain; the LLM's individual reading choices add
  +0.014 beyond that, not distinguishable from zero. Rules cannot make that call (+0.022, not significant), and the
  LLM's search queries add little once dense backfill is there. Per token, the LLM's picks are more precise: with
  the same 3,671 tokens and no backfill they reach recall 0.383 against 0.279 for dense (+0.104, 95% CI +0.050 to
  +0.154).
- **Next:** a single LLM call that names the product categories, then their overviews and dense backfill, which
  should keep most of the gain without a 16-step loop. Not run yet.

## Multi-agent system: MCP tools, A2A specialist agents, an orchestrator

The retrieval work above, turned into a running multi-agent service on two open protocols: the knowledge base is an
**MCP server** (Model Context Protocol, official Python SDK 2.x), each specialist is an **A2A agent** (Agent2Agent
protocol 1.0, official `a2a-sdk`) with its own agent card, and an **orchestrator** discovers the agents from their cards,
routes each case, calls the chosen specialists in parallel and merges what they found under one reading budget.
The split follows the data: 59 of the 97 cases need policies from two or more product areas.

```mermaid
flowchart LR
    C[Customer case] --> O[Orchestrator]
    O -- "route: which areas?" --> M
    O -- "A2A (JSON-RPC), in parallel" --> A1[Cards agent]
    O --> A2[Personal accounts agent]
    O --> A3[Business accounts agent]
    O --> A4[Bank policies and payments agent]
    A1 & A2 & A3 & A4 -- "MCP tools: search_policies,<br/>list_products, read_documents" --> M[(MCP server:<br/>698 policy documents)]
    O -- "merge + backfill" --> R[Reading list within 16k tokens]
```

| Piece | File | What it does |
| --- | --- | --- |
| Knowledge base | `src/agentlab/serve/kb.py` | search (optionally within product areas), list products, read; bad input raises an error that names the fix |
| MCP server | `src/agentlab/serve/mcp_server.py` | three tools with typed, structured output, two resources; stdio or Streamable HTTP |
| Specialist agents | `specialists.py`, `agent.py`, `a2a_agent.py` | 4 specialists + a generalist baseline; rule policy (no LLM) or LLM policy (the search loop above, scoped); served over A2A |
| Orchestrator | `src/agentlab/serve/orchestrator.py` | discovers agents from cards; rule router (one search, owners of the top hits) or LLM router (reads the cards); parallel dispatch; merge and backfill |
| Evaluation | `scripts/multiagent_eval.py` | 4 systems on 97 cases over real HTTP, routing accuracy, MCP and A2A parity, bad-input checks, latency per layer |

**Run it** (four terminals, or `notebooks/colab_multiagent_gpu.ipynb` for everything on one GPU):

```bash
pip install -e ".[rag,serve]"
python -m agentlab.serve.mcp_server --tau2-data $TAU2 --retriever dense --transport http --port 8001
python -m agentlab.serve.a2a_agent --specialist cards --port 9101        # and personal_accounts 9102, business_accounts 9103, bank_policies 9104
python -m agentlab.serve.orchestrator --agents http://127.0.0.1:9101 http://127.0.0.1:9102 http://127.0.0.1:9103 http://127.0.0.1:9104 \
    --case "I want a credit card with no annual fee and need to close my old savings account"
```

Add `--policy llm --llm-url http://127.0.0.1:8000` to the agents (and `--router llm` to the orchestrator) for LLM agents
on any OpenAI-compatible server (vLLM, Ollama). The MCP server also works in Claude Desktop or an IDE over stdio:

```json
{"mcpServers": {"banking-policies": {"command": "python",
  "args": ["-m", "agentlab.serve.mcp_server", "--tau2-data", "/path/to/tau2-bench/data"]}}}
```

### Evaluation

GPU run: A100 40 GB, Qwen3-4B-Instruct-2507 on vLLM shared by every agent and the router, dense retriever
(Qwen3-Embedding-0.6B), all 97 cases, 16k-token reading budget, 8 cases at a time, every call over real HTTP
([`results/serve/`](results/serve/)). The main system is LLM agents with an LLM router that reads the agent cards:

| System | Recall of required docs | All required found | Gain vs single agent (95% CI) | Latency P50 / P99 per case | Cases per minute |
| --- | --- | --- | --- | --- | --- |
| Single-shot dense retrieval (no agent) | 0.576 | 14% | -0.081 (-0.113 to -0.050) | - | - |
| Single generalist LLM agent | 0.657 | 14% | - | 5.3 s / 13.5 s | 80 |
| **Multi-agent: LLM router + 4 LLM specialists** | **0.686** | **18%** | **+0.029 (+0.000 to +0.057)** | 9.1 s / 41.9 s | 42 |
| Multi-agent, perfect routing (upper bound) | 0.762 | 28% | +0.105 (+0.070 to +0.143) | 6.7 s / 35.6 s | 55 |

Which part does the work, across the three GPU configurations and the CPU check:

| Configuration | Single agent | Multi-agent | Perfect routing | Router: recall / precision / exact set |
| --- | --- | --- | --- | --- |
| Dense, rule agents, rule router | 0.592 | 0.589 | 0.715 | 0.87 / 0.71 / 27% |
| Dense, LLM agents, rule router | 0.668 | 0.650 | 0.761 | 0.87 / 0.71 / 27% |
| **Dense, LLM agents, LLM router** | **0.657** | **0.686** | **0.762** | **0.96 / 0.73 / 40%** |
| BM25, rule agents, rule router (CPU) | 0.321 | 0.255 | 0.460 | 0.93 / 0.56 / 9% |

What it shows:
- **The multi-agent system beats a single agent only with the LLM router**, and only just: +0.029 recall, a 95% interval
  whose lower end touches zero. With the rule router the specialists tie or lose. The LLM router reads the agent
  cards, finds the needed specialists more often (recall 0.96 vs 0.87, exact set 40% vs 27%) and calls fewer extra
  ones (2.10 agents per case vs 1.64 needed); against the rule router, with the same LLM agents, it gains +0.036
  (-0.003 to +0.075).
- **Routing is where the headroom is.** With perfect routing the same specialists reach 0.762, +0.105 over one agent
  in every GPU configuration. Better routing, not better agents, is the next step.
- **It costs time.** The multi-agent system answers in 9.1 s at the median against 5.3 s for one agent, and handles
  half as many cases per minute: the specialists run in parallel (1.8x less waiting than running them one after
  another), but the router's LLM call comes first and the slowest specialist sets the pace.
- **The LLM matters more than the architecture:** an LLM single agent beats a rule-based one by +0.065 (+0.032 to
  +0.096), more than the multi-agent design adds on top.
- **Consistency with the offline study:** the single LLM agent here (0.657, served through vLLM, A2A and MCP) lands
  within 0.006 of the offline LLM search loop with dense backfill (0.663, section above).
- **The protocols change nothing and fail safely:** 497 of 497 MCP calls identical to direct calls; all 97 cases
  identical through A2A to the in-process agents (rule policy, where the agents are deterministic); 9 of 9 malformed
  tool calls answered with an error that names the problem. MCP tool latency on the GPU run: search 146 ms P50
  (1.2 s P99 under load), list products 14 ms, read 8 ms; discovering 5 agent cards took 184 ms.

Three bugs the tests and the live runs caught, each the kind that reaches production: an MCP session opened in one async
task and closed in another (the library refuses; fixed by one session per unit of work); a client reusing an HTTP
connection the agent's server had already closed as idle (fixed by expiring idle connections first, plus one retry,
safe because research is read-only); and an async HTTP client shared across event loops. Tests:
`tests/test_serve.py` (CPU, in CI), including the A2A + MCP path over real HTTP against the in-process result.

### Related work

[τ-Knowledge (Sierra, arXiv 2603.04370)](https://arxiv.org/abs/2603.04370) introduced this banking domain and evaluated
frontier models end to end with several search methods: the best pass^1 with retrieval was 25.52% (GPT-5.2, terminal
search) and 39.69% with the required documents given directly; reranking gave no significant gain. Its authors note
that they assumed unrestricted search, and that a limited search budget may make the retrieval choice matter more.
This repo works in that setting: small open models, a fixed token budget, and the retrieval layer scored on its own
with the benchmark's document labels.

## End-to-end runner (built and tested, not run at scale)

One YAML file describes one measured run: the agent model and where it is served, the fixed
customer-simulator model, the domain and scenarios, and the hardware and its price.

```bash
pip install -e ".[dev]"
pytest -q                                          # no GPU needed
python -m agentlab run configs/smoke_mock.yaml     # fake model replies, checks the pipeline in seconds
python -m agentlab report                          # results/summary.md + accuracy-vs-cost chart
```

`agentlab run` calls `tau2 run`, samples GPU memory, utilisation and power with `nvidia-smi`
during the run, and saves the results with the configuration that produced them. The metrics
use τ³-bench's own success definition; cost per conversation is GPU price x run time /
conversations.

**On a GPU:** open `notebooks/kaggle_t4_baseline.ipynb` on Kaggle (GPU T4 x2, Internet on) and
use Save & Run All. It serves the customer simulator on one GPU and the agent on the other with
vLLM, then runs 10 and 40 banking scenarios.

**Locally with Ollama:** `configs/laptop_ollama_qwen3b.yaml` (smoke runs only: a 3B customer
simulator is too weak for measured results).

## Layout

```
src/agentlab/
  config.py    experiment YAML: agent and customer endpoints, domain, serving (engine, precision, GPU, price)
  runner.py    builds and runs the tau2 command; samples GPUs; saves run.json
  gpu.py       nvidia-smi sampler: peak memory, utilisation, power per GPU
  metrics.py   pass^k, turns, tool calls, tokens, decode tokens/s, $ per conversation
  report.py    comparison table and accuracy-vs-cost chart
  rag/         retrieval evaluation, strategies, the LLM search loop
  serve/       kb.py, mcp_server.py, specialists.py, agent.py, a2a_agent.py, orchestrator.py (multi-agent system)
scripts/       rag_eval.py, llm_search_loop.py, search_loop_ablation.py, multiagent_eval.py, make_figures.py, serve_vllm.sh
configs/       smoke, laptop and Kaggle templates
notebooks/     Kaggle T4 baseline, search-loop runs, Colab GPU multi-agent run
```

## License

MIT. τ³-bench is MIT-licensed by Sierra Research.
