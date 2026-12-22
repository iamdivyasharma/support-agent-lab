"""Retrieval evaluation on tau-bench banking: which retriever should the support agent use, and how
much context does it cost to give the agent every policy it needs?

    python scripts/rag_eval.py --tau2-data /path/to/tau2-bench/data            # all retrievers
    python scripts/rag_eval.py --tau2-data ... --only bm25                     # no model downloads
Writes results/rag/rag_eval.md and rag_eval.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from agentlab.rag.data import load_docs, load_queries, request_only
from agentlab.rag.metrics import depth_to_find_all, evaluate
from agentlab.rag.retrievers import BM25, Dense, Hybrid, Reranked

BUDGETS = (4_000, 8_000, 16_000, 32_000)


def tokens(text: str) -> int:
    return max(1, len(text) // 4)  # ~4 characters per token for English; exact counts vary by tokenizer


def context_cost(rankings, queries, doc_tokens) -> dict:
    """Tokens of retrieved text the agent must read before every required document has appeared."""
    need = []
    for r, q in zip(rankings, queries, strict=True):
        d = depth_to_find_all(r, q.relevant)
        need.append(sum(doc_tokens[x] for x in r[:d]) if d else None)
    found = [n for n in need if n is not None]
    out = {"tasks_all_found_in_ranking": len(found), "tasks": len(need)}
    if found:
        out |= {"median_tokens": float(np.median(found)), "p90_tokens": float(np.percentile(found, 90))}
    for b in BUDGETS:
        out[f"fits_{b // 1000}k"] = sum(n is not None and n <= b for n in need) / len(need)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tau2-data", required=True)
    p.add_argument("--embedder", default="Qwen/Qwen3-Embedding-0.6B")
    p.add_argument("--reranker", default="BAAI/bge-reranker-v2-m3")
    p.add_argument("--only", choices=["bm25", "dense", "all"], default="all")
    p.add_argument("--depth", type=int, default=100, help="ranking depth kept for metrics and context cost")
    p.add_argument("--rewriter", default=None, help="LLM for query rewriting, e.g. Qwen/Qwen2.5-3B-Instruct (needs a GPU)")
    p.add_argument("--out", type=Path, default=Path("results/rag"))
    a = p.parse_args()

    docs, queries = load_docs(a.tau2_data), load_queries(a.tau2_data)
    doc_tokens = {d.id: tokens(d.text) for d in docs}
    texts, gold = [q.text for q in queries], [q.relevant for q in queries]
    print(f"{len(docs)} documents (mean {np.mean(list(doc_tokens.values())):.0f} tokens), {len(queries)} tasks, "
          f"{np.mean([len(g) for g in gold]):.1f} required documents per task")

    systems = [BM25(docs)]
    if a.only in ("dense", "all"):
        dense = Dense(docs, a.embedder)
        systems += [dense, Hybrid([systems[0], dense])]
        if a.only == "all":
            systems.append(Reranked(systems[-1], docs, a.reranker))

    modes = {"full": texts, "request": [request_only(t) for t in texts]}
    rewritten = None
    if a.rewriter:
        from agentlab.rag.rewrite import multi_query_rank, rewrite_queries

        t0 = time.perf_counter()
        rewritten = rewrite_queries(modes["request"], a.rewriter)
        print(f"rewrote {len(texts)} queries in {time.perf_counter() - t0:.0f} s; example: {rewritten[0]}")

    rows = []
    for s in systems:
        runs = {m: (lambda q=q, s=s: s.rank(q, a.depth)) for m, q in modes.items()}
        if rewritten:
            runs["rewrite"] = lambda s=s: multi_query_rank(s, rewritten, a.depth)
        for mode, run in runs.items():
            t0 = time.perf_counter()
            ranked = run()
            ms = (time.perf_counter() - t0) / len(texts) * 1000
            m = evaluate(ranked, gold)
            name = f"{s.name} [{mode}]"
            rows.append({"system": name, "query": mode, **m, "ms_per_query": ms, "context": context_cost(ranked, queries, doc_tokens)})
            print(f"{name}: recall@10 {m['recall@10']:.3f}, all_found@20 {m['all_found@20']:.3f}, ndcg@10 {m['ndcg@10']:.3f}")

    a.out.mkdir(parents=True, exist_ok=True)
    if rewritten:
        (a.out / "rewritten_queries.json").write_text(json.dumps(dict(zip([q.task_id for q in queries], rewritten, strict=True)), indent=1), encoding="utf-8")
    meta = {"documents": len(docs), "tasks": len(queries), "mean_required_docs": float(np.mean([len(g) for g in gold])),
            "mean_doc_tokens": float(np.mean(list(doc_tokens.values())))}
    (a.out / "rag_eval.json").write_text(json.dumps({"meta": meta, "results": rows}, indent=2), encoding="utf-8")

    L = ["# Retrieval evaluation: tau-bench banking knowledge base", "",
         f"{meta['documents']} policy documents (about {meta['mean_doc_tokens']:.0f} tokens each). {meta['tasks']} customer tasks, each "
         f"labelled by the benchmark with the documents it needs ({meta['mean_required_docs']:.1f} on average). Query = the "
         "customer's situation from the task, simulator stage directions removed. Query modes: [full] the whole situation "
         "(~550 words, persona included); [request] only the sentences stating what the customer needs; [rewrite] an LLM "
         "writes 3 short search queries, fused with RRF.", "",
         "| Retriever | Recall@5 | Recall@10 | Recall@20 | All needed docs in top 20 | nDCG@10 | MRR | ms/query |",
         "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        L.append(f"| {r['system']} | {r['recall@5']:.3f} | {r['recall@10']:.3f} | {r['recall@20']:.3f} | {r['all_found@20']:.2f} | "
                 f"{r['ndcg@10']:.3f} | {r['mrr']:.3f} | {r['ms_per_query']:.0f} |")
    L += ["", "## Context cost: tokens the agent reads before it has every required document", "",
          "| Retriever | Median tokens | 90th percentile | Tasks fully covered within 4k / 8k / 16k / 32k tokens |", "| --- | --- | --- | --- |"]
    for r in rows:
        c = r["context"]
        L.append(f"| {r['system']} | {c.get('median_tokens', float('nan')):,.0f} | {c.get('p90_tokens', float('nan')):,.0f} | "
                 + " / ".join(f"{c[f'fits_{b // 1000}k'] * 100:.0f}%" for b in BUDGETS) + " |")
    (a.out / "rag_eval.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
