"""Does an LLM that decides what to search next cover the required policies better than fixed rules?

    python scripts/llm_search_loop.py --tau2-data /path/to/tau2-bench/data --model Qwen/Qwen3-4B-Instruct-2507
Runs on one T4. Writes results/rag/search_loop.md, search_loop.json and the per-task traces.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import time
from collections import Counter
from pathlib import Path

from agentlab.rag.data import load_docs, load_queries
from agentlab.rag.retrievers import Dense
from agentlab.rag.search_loop import SearchEnv, hf_generator, run_loop
from agentlab.rag.strategies import Catalog


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tau2-data", required=True)
    p.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    p.add_argument("--embedder", default="Qwen/Qwen3-Embedding-0.6B")
    p.add_argument("--budget", type=int, default=16_000, help="tokens of policy text the agent may read")
    p.add_argument("--max-steps", type=int, default=16)
    p.add_argument("--limit", type=int, default=None, help="first N tasks only (quick check)")
    p.add_argument("--out", type=Path, default=Path("results/rag"))
    a = p.parse_args()

    docs, queries = load_docs(a.tau2_data), load_queries(a.tau2_data)
    queries = queries[: a.limit] if a.limit else queries
    env = SearchEnv(docs, Dense(docs, a.embedder), Catalog(docs), budget=a.budget)
    gen = hf_generator(a.model)
    t0 = time.perf_counter()
    eps = run_loop(env, {q.task_id: q.text for q in queries}, gen, a.max_steps)
    wall = time.perf_counter() - t0

    gold = {q.task_id: q.relevant for q in queries}
    recall = [len(set(e.read) & gold[e.task_id]) / len(gold[e.task_id]) for e in eps]
    allf = [float(gold[e.task_id] <= set(e.read)) for e in eps]
    acts = Counter(s.get("action") for e in eps for s in e.steps)
    summary = {
        "model": a.model, "tasks": len(eps), "budget_tokens": a.budget, "max_steps": a.max_steps,
        "recall_of_read_docs": st.mean(recall), "all_required_read": st.mean(allf),
        "mean_tokens_read": st.mean(e.tokens for e in eps), "mean_docs_read": st.mean(len(e.read) for e in eps),
        "mean_steps": st.mean(len(e.steps) for e in eps), "finished_with_done": st.mean(e.done for e in eps),
        "actions": dict(acts), "wall_minutes": wall / 60,
    }
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "search_loop.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (a.out / "search_loop_traces.json").write_text(json.dumps(
        [{"task": e.task_id, "steps": e.steps, "read": e.read, "required": sorted(gold[e.task_id])} for e in eps],
        indent=1), encoding="utf-8")
    L = [f"# LLM-driven search loop ({a.model.split('/')[-1]}, {len(eps)} tasks, budget {a.budget:,} tokens, up to {a.max_steps} steps)", "",
         "| Recall of required docs (among docs read) | All required docs read | Docs read | Tokens read | Steps | Ended with 'done' |",
         "| --- | --- | --- | --- | --- | --- |",
         f"| {summary['recall_of_read_docs']:.3f} | {summary['all_required_read'] * 100:.0f}% | {summary['mean_docs_read']:.1f} | "
         f"{summary['mean_tokens_read']:,.0f} | {summary['mean_steps']:.1f} | {summary['finished_with_done'] * 100:.0f}% |", "",
         f"Actions taken: {dict(acts)}. Wall time {wall / 60:.1f} min on one GPU."]
    (a.out / "search_loop.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
