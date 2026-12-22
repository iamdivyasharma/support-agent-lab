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
| Baseline on Kaggle T4 x2 (Qwen2.5-7B AWQ) | _run me_ |
| Model study: models x precisions x GPUs | Week 2 |
| vLLM vs TensorRT-LLM, FP8 on an Ada GPU | Week 3 |
| Adversarial scenarios, CI gate, small/large router | Week 4 |

## Retrieval (RAG) evaluation

The agent answers from 698 policy documents, and each of the 97 tasks lists the documents it needs
(9.8 on average). `scripts/rag_eval.py` uses those lists as labels to compare retrievers (BM25,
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
  eligibility, a specific product) from what it has already read. That is the next experiment: an LLM-driven search
  loop inside the agent, measured on the same answer key and then on the full benchmark.
- **Design decision this supports:** dense retrieval as the agent's search tool, multiple targeted searches per
  conversation, and a structured product table for comparison questions, evaluated with all-documents-found, not only
  recall.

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
scripts/       serve_vllm.sh, serve_trtllm.sh
configs/       smoke, laptop and Kaggle templates
notebooks/     Kaggle T4 baseline
```

## License

MIT. τ³-bench is MIT-licensed by Sierra Research.
