"""Which multi-search strategy gives the agent every required policy within its context budget?

    python scripts/search_strategies.py --tau2-data /path/to/tau2-bench/data
Uses dense retrieval (the best single retriever in rag_eval) and no LLM. Writes results/rag/strategies.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentlab.rag.data import load_docs, load_queries
from agentlab.rag.metrics import evaluate
from agentlab.rag.retrievers import Dense
from agentlab.rag.strategies import Catalog, run_strategies

BUDGETS = (4_000, 8_000, 16_000)


def coverage_within(ranked: list[str], relevant: set[str], doc_tokens: dict[str, int], budget: int) -> tuple[float, float]:
    """Read down the list until the budget is spent: (share of required docs seen, 1 if all seen)."""
    used, seen = 0, set()
    for d in ranked:
        if used + doc_tokens[d] > budget:
            break
        used += doc_tokens[d]
        seen.add(d)
    hit = len(seen & relevant) / len(relevant)
    return hit, float(hit == 1.0)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tau2-data", required=True)
    p.add_argument("--embedder", default="Qwen/Qwen3-Embedding-0.6B")
    p.add_argument("--out", type=Path, default=Path("results/rag"))
    a = p.parse_args()

    docs, queries = load_docs(a.tau2_data), load_queries(a.tau2_data)
    doc_tokens = {d.id: max(1, len(d.text) // 4) for d in docs}
    runs = run_strategies(Dense(docs, a.embedder), Catalog(docs), [q.text for q in queries])
    gold = [q.relevant for q in queries]

    rows = []
    for name, ranked in runs.items():
        m = evaluate(ranked, gold)
        row = {"strategy": name, **m}
        for b in BUDGETS:
            cov = [coverage_within(r, g, doc_tokens, b) for r, g in zip(ranked, gold, strict=True)]
            row[f"recall_within_{b // 1000}k"] = sum(c[0] for c in cov) / len(cov)
            row[f"all_within_{b // 1000}k"] = sum(c[1] for c in cov) / len(cov)
        rows.append(row)
        print(f"{name}: recall@10 {m['recall@10']:.3f}, recall within 8k {row['recall_within_8k']:.3f}, all within 16k {row['all_within_16k']:.2f}")

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "strategies.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    L = ["# Multi-search strategies (dense retrieval, no LLM)", "",
         "Reading list per task, scored against the benchmark's required documents. 'Within Nk' = the agent reads down the list "
         "until N tokens of policy text are spent.", "",
         "| Strategy | Recall@10 | Recall within 4k / 8k / 16k tokens | All required docs within 4k / 8k / 16k |", "| --- | --- | --- | --- |"]
    for r in rows:
        L.append(f"| {r['strategy']} | {r['recall@10']:.3f} | " + " / ".join(f"{r[f'recall_within_{b // 1000}k']:.2f}" for b in BUDGETS)
                 + " | " + " / ".join(f"{r[f'all_within_{b // 1000}k'] * 100:.0f}%" for b in BUDGETS) + " |")
    (a.out / "strategies.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
