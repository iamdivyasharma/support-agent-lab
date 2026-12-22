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
every required policy. Runs on free Colab: `notebooks/colab_rag_eval.ipynb`. Results: _run me_.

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
