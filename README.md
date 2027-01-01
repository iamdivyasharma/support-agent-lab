# support-agent-lab

**What does it take to run a reliable AI customer-support agent for a bank, and how cheaply?**
This repo measures it: task success, speed, GPU memory and cost per conversation across models,
quantization levels, serving engines (vLLM, TensorRT-LLM) and GPUs, on
[τ³-bench](https://github.com/sierra-research/tau2-bench)'s banking domain: 698 policy and
product documents, account tools, and 97 scenarios played by a simulated customer with a known
correct outcome.

- [DESIGN.md](DESIGN.md): the system design: requirements, architecture, capacity plan,
  release gate, failure modes.
- [results/summary.md](results/summary.md): every measured run, scored the same way.

## Status

| Part | State |
| --- | --- |
| Experiment runner, GPU sampler, metrics (pass^k, tokens/s, $/conversation), report | Done, tested on real τ³-bench output |
| Design document | v1 |
| Retrieval evaluation: 5 retrievers, 97 tasks | Done (Colab T4) |
| LLM-driven search loop vs dense baseline | Done (Kaggle 2x T4): +0.101 recall with dense backfill |
| Ablation: which LLM decision carries the gain | Done: the LLM's choice of product categories carries most of it |
| Baseline on Kaggle T4 x2 (Qwen2.5-7B AWQ) | Not published |
| Model study: models x precisions x GPUs | Week 2 |
| vLLM vs TensorRT-LLM, FP8 on an Ada GPU | Week 3 |
| Adversarial scenarios, CI gate, small/large router | Week 4 |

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

First run: CPU, BM25 retriever, rule-based agents and router, all 97 cases, every call over HTTP
([`results/serve/multiagent_eval_bm25_rules_rules.md`](results/serve/multiagent_eval_bm25_rules_rules.md)):

| System (16k-token reading budget) | Recall of required docs | Gain vs single agent (95% CI) |
| --- | --- | --- |
| Single-shot retrieval (no agent) | 0.239 | -0.082 (-0.125 to -0.047) |
| Single generalist agent | 0.321 | - |
| Multi-agent: orchestrator + 4 specialists | 0.255 | -0.067 (-0.105 to -0.032) |
| **Multi-agent with perfect routing** (routing from the answer key) | **0.460** | **+0.139 (+0.099 to +0.179)** |

![Recall of each system, by configuration](results/rag/figures/multiagent.png)

- **Specialists are worth it, if the routing is right.** With the answer key's routing, four narrow agents beat one
  generalist by 0.139 recall. With the rule router they lose: it called 2.69 agents per case where 1.64 were needed
  (routing recall 0.93, precision 0.56), so the reading budget was spread over areas the case did not need.
  The router, not the agents, is what the multi-agent design depends on.
- **The protocols change nothing:** 497 of 497 MCP searches, listings and reads were identical to direct calls, and all
  97 cases gave exactly the in-process agents' reading list through A2A.
- **Bad input is answered, not guessed:** 9 of 9 malformed tool calls (empty query, unknown area or document, too many
  ids, a string for a number) returned an error that names the problem, which an LLM agent can correct.
- **Parallel calls:** the specialists' combined work took 2.5x longer than the orchestrator's wait for them.
- Latency in this run is not representative: all six servers shared one Python process on a CPU. The GPU run measures
  it properly.
- **GPU run (dense retriever, Qwen3-4B agents, LLM router that reads the agent cards): pending**
  (`notebooks/colab_multiagent_gpu.ipynb`). It tests whether an LLM router closes the gap to perfect routing.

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

## Results

_Filled in by `python -m agentlab report` as runs complete._

## How it works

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
