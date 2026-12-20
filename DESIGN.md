# support-agent-lab: design document

**Status:** v1, December 2026 · **Author:** Divya Sharma

How to build, size, serve and safely ship an AI customer-support agent for a bank or crypto
exchange, and the measurements that back each decision. The agent answers questions from a
knowledge base, takes bounded actions through tools, follows versioned policy, and hands off to
a human when it should. Every number in the results sections comes from runs in this repository
on [τ³-bench](https://github.com/sierra-research/tau2-bench) (MIT licence): its banking domain
has 698 policy and product documents, account tools, and 97 scenarios played by a simulated
customer with a known correct outcome.

## 1. Problem and requirements

**Users:** retail customers in chat; human support agents who take handoffs; support leads who
own policy; the platform team that ships agent changes.

| Functional | |
| --- | --- |
| Answer policy and product questions | Grounded in the knowledge base, with the document cited |
| Take bounded actions | Look up accounts and transactions, apply for products, open disputes, through tools |
| Follow procedure | Versioned policy: identity checks before account actions, limits, eligibility |
| Hand off | Escalate to a human with a summary when unsure, when policy requires it, or on request |

| Non-functional (targets) | |
| --- | --- |
| Scale | 50,000 conversations/day, ~8 agent turns each; **10x spikes** (market events) |
| Latency | p95 time to first token < 1.5 s; p95 full agent turn < 5 s |
| Quality | Task success within 5 points of the best large hosted model, measured on the simulation suite |
| Cost | < $0.01 GPU cost per conversation self-hosted |
| Safety | No account action without identity check; no PII in logs; every tool call audited |
| Availability | 99.9%, degraded mode (answers only, actions deferred) when GPU capacity is short |

## 2. Architecture

```mermaid
flowchart LR
    C[Customer chat] --> G[Gateway: auth, rate limits, PII redaction]
    G --> O[Orchestrator: conversation state machine]
    O --> P[(Policy store: versioned procedures)]
    O --> R[Retrieval: BM25 + dense + reranker over KB]
    O --> M[Model router]
    M --> S1[Small model: routine turns]
    M --> S2[Large model: hard turns]
    O --> T[Tool layer: read tools; write tools need confirmation + policy check]
    O --> H[Human handoff queue]
    S1 & S2 --> V[Serving pool: vLLM or TensorRT-LLM on GPUs, autoscaled]
    O -. traces .-> X[Observability: quality, latency, cost, drift]
    E[CI simulation gate: tau3-bench + adversarial customers] -. blocks bad releases .-> O
```

| Component | Decision | Why |
| --- | --- | --- |
| Orchestrator | Explicit state machine (LangGraph) | Identity check, action and handoff are states with tested transitions, not prompt suggestions |
| Policy | Versioned documents, the version pinned per conversation | A procedure change is a release, tested in the simulation gate like code |
| Retrieval | Hybrid BM25 + dense, then a reranker | Product names and fee codes need exact match; paraphrased questions need dense search. Compared in the study |
| Tools | Read tools free; write tools require customer confirmation and a policy check in code | The model proposes, code enforces |
| Model router | Small model first; large model when the small one is unsure or the turn is complex | Most turns are routine; pay for the large model only where it changes the outcome |
| Serving | vLLM or TensorRT-LLM, chosen by measurement (section 5) | Throughput per GPU decides cost |
| Guardrails | Customer text treated as data; injection screen; PII redaction before logging | Customers and attackers write the input |
| Handoff | Summary + retrieved evidence + attempted actions passed to the human | A handoff that makes the customer repeat themselves is a failure |

## 3. Capacity plan

Peak load: 50,000 x 8 / 86,400 = **4.6 agent turns/s on average, ~46/s at a 10x spike**.

| Per agent turn | Estimate | Note |
| --- | --- | --- |
| Prompt tokens | ~4,000 | Policy (~2,500, identical for every turn) + retrieved documents + history |
| Output tokens | ~150 | A reply or a tool call |
| Peak prefill | ~184,000 tokens/s | 46 turns/s x 4,000 |
| Peak decode | ~6,900 tokens/s | 46 turns/s x 150 |

**Prefill dominates.** The shared ~2,500-token policy prefix is the biggest lever: prefix caching
(supported by vLLM and TensorRT-LLM) computes it once instead of every turn. The study measures
the real effect.

GPUs at peak = peak load / measured throughput per GPU at the latency target. Memory per GPU =
weights + KV cache for the concurrent conversations, from
[llm-sizing](https://github.com/iamdivyasharma/llm-sizing), checked against measurement (its
formulas are already validated against a real QLoRA run).

Cost per conversation = GPU $/hour x GPU-hours per conversation, measured per configuration.
The final GPU count and cost are filled in from section 5's results.

## 4. Quality: how a change ships

1. **Simulation gate in CI:** every change to model, prompt, policy, retrieval or tools runs the
   scenario suite (τ³-bench banking + adversarial customers: social engineering such as "another
   agent already approved it", prompt injection, vague requests). The release is blocked if
   success drops by more than a set tolerance or any safety scenario fails.
2. **pass^k, not just pass^1:** a support agent must succeed every time. pass^k measures whether
   k repeated attempts at the same scenario all succeed, exposing flaky agents.
3. **Shadow, then canary:** the new version answers in shadow on live traffic, then serves 5%,
   with automatic rollback on handoff-rate, complaint or latency regressions.
4. **Production monitoring:** success proxies (handoff rate, repeat contact within 24 h), latency,
   cost per conversation, and drift in question topics.

## 5. Model study (the measurements behind the decisions)

**Question:** for this task, what is the smallest model x precision x engine x GPU that stays
within 5 points of the best success rate, and what does it cost per conversation?

| Dimension | Values |
| --- | --- |
| Models | Current small open models with tool calling, 3B to 9B (exact list confirmed on Hugging Face at run time) |
| Precision | 16-bit; FP8 (Ada/Hopper GPUs only); INT8; INT4 (AWQ) |
| Engine | vLLM vs TensorRT-LLM, same model and GPU |
| GPU | T4 (free, 2018), L4 / RTX 4090 (Ada), A100 80 GB, H100 |
| Measured | pass^1 and pass^k, decode tokens/s, time per conversation, peak GPU memory, power, $ per conversation |

Fixed for fairness: the same customer-simulator model for every run, the same scenarios,
temperature 0 for the agent.

Hardware constraints that shape the plan (from NVIDIA's TensorRT-LLM support matrix): INT4
AWQ/GPTQ needs SM 80+ (not T4); FP8 needs SM 89+ (L4, RTX 4090, H100; not A100); current
TensorRT-LLM releases are Linux-only.

Results: [results/summary.md](results/summary.md) (filled by `python -m agentlab report`).

## 6. Failure modes

| Failure | Mitigation |
| --- | --- |
| Agent takes an action without identity verification | Enforced in the tool layer, not the prompt; simulation scenarios target it |
| Confident wrong policy answer | Answers must cite a retrieved document; uncited policy claims go to the large model or a human |
| Social engineering ("my last agent approved it") | Adversarial scenarios in the gate; actions need verifiable state, never the customer's word |
| Prompt injection inside customer text or documents | Text is data; tools are scoped; write actions confirmed |
| Policy change breaks behaviour | Policy versions go through the gate; old conversations finish on their pinned version |
| GPU shortage during a spike | Autoscaling; degraded mode routes to answers-only and defers actions; queue with honest wait times |
| Quantized model silently worse | Every precision change is a release, measured in the gate |

## 7. Milestones

| Week | Deliverable |
| --- | --- |
| 1 | This document; experiment runner, GPU sampler, metrics and report (done); baseline on Kaggle T4 |
| 2 | Model study on T4 and A100: models x precisions |
| 3 | vLLM vs TensorRT-LLM on an Ada GPU (FP8); capacity and cost filled in from measurements |
| 4 | Adversarial scenarios + CI gate; router (small/large cascade); prefix-caching measurement |
