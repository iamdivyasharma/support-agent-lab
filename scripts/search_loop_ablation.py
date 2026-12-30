"""Where does the LLM search loop's gain come from? Ablation on saved traces (no agent rerun).

Every variant reads documents in some order until the same 16k-token budget is spent, then fills the rest from
the dense ranking of the customer's request. Only the prefix differs:

    baseline           nothing first (the published single-shot dense result)
    rule catalog       product overviews of the category dense retrieval points to (no LLM; strategies.md 'catalog')
    llm categories     product overviews of the categories the LLM chose with list_products (LLM picks categories only)
    llm search hits    top results of the LLM's own search queries, in order (LLM writes queries, does not choose reads)
    llm reads          the documents the LLM chose to read (the published loop + backfill result)

If 'llm reads' beats every variant that removes an LLM decision, the gain comes from the LLM's reading choices.
A last check compares the LLM's reads alone with dense retrieval at the same number of tokens per task.

    python scripts/search_loop_ablation.py --tau2-data <tau2-bench/data> --traces results/rag/search_loop_traces.json
"""

from __future__ import annotations

import argparse
import json
import random
import statistics as st
from pathlib import Path

from scipy.stats import binomtest

from agentlab.rag.data import load_docs, load_queries
from agentlab.rag.strategies import Catalog

BUDGET = 16_000


def fill(first, rest, tok, budget=BUDGET):
    used, seen = 0, []
    for d in list(first) + list(rest):
        if d in seen or d not in tok:
            continue
        if used + tok[d] > budget:
            break
        used += tok[d]
        seen.append(d)
    return seen


def boot_ci(diffs, n=10_000, seed=0):
    rnd = random.Random(seed)
    b = sorted(st.mean(rnd.choices(diffs, k=len(diffs))) for _ in range(n))
    return st.mean(diffs), b[int(0.025 * n)], b[int(0.975 * n)]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tau2-data", required=True)
    p.add_argument("--traces", type=Path, default=Path("results/rag/search_loop_traces.json"))
    p.add_argument("--out", type=Path, default=Path("results/rag"))
    p.add_argument("--retriever", choices=["dense", "bm25"], default="dense")
    p.add_argument("--embedder", default="Qwen/Qwen3-Embedding-0.6B")
    p.add_argument("--top", type=int, default=10, help="results per agent search query (the loop used 10)")
    a = p.parse_args()

    docs, queries = load_docs(a.tau2_data), load_queries(a.tau2_data)
    tok = {d.id: max(1, len(d.text) // 4) for d in docs}
    gold = {q.task_id: q.relevant for q in queries}
    text = {q.task_id: q.text for q in queries}
    traces = {t["task"]: t for t in json.loads(a.traces.read_text(encoding="utf-8"))}
    ids = [q.task_id for q in queries if q.task_id in traces]
    if a.retriever == "dense":
        from agentlab.rag.retrievers import Dense
        ret = Dense(docs, a.embedder)
    else:
        from agentlab.rag.retrievers import BM25
        ret = BM25(docs)
    ranked = dict(zip(ids, ret.rank([text[t] for t in ids], 100), strict=True))
    agent_q = [(t, s["query"]) for t in ids for s in traces[t]["steps"] if s.get("action") == "search" and s.get("query")]
    hits = {}
    if agent_q:
        for (t, _), r in zip(agent_q, ret.rank([q for _, q in agent_q], a.top), strict=True):
            hits.setdefault(t, []).extend(r)
    cat = Catalog(docs)

    def llm_cats(t):
        out = []
        for s in traces[t]["steps"]:
            if s.get("action") == "list_products":
                out += cat.overviews(s.get("category", ""))
        return out

    systems = {
        f"baseline: {a.retriever} single-shot": {t: fill([], ranked[t], tok) for t in ids},
        "rule catalog + backfill (no LLM)": {t: fill(cat.overviews(cat.category_of(ranked[t])), ranked[t], tok) for t in ids},
        "LLM categories + backfill": {t: fill(llm_cats(t), ranked[t], tok) for t in ids},
        "LLM search hits + backfill": {t: fill(hits.get(t, []), ranked[t], tok) for t in ids},
        "LLM reads + backfill": {t: fill(traces[t]["read"], ranked[t], tok) for t in ids},
    }

    def rec(read):
        return {t: len(set(read[t]) & gold[t]) / len(gold[t]) for t in ids}

    def allf(read):
        return {t: float(gold[t] <= set(read[t])) for t in ids}

    R = {k: rec(v) for k, v in systems.items()}
    A = {k: allf(v) for k, v in systems.items()}
    base, full = f"baseline: {a.retriever} single-shot", "LLM reads + backfill"
    rows = []
    for k in systems:
        row = {"system": k, "recall": st.mean(R[k].values()), "all_found": st.mean(A[k].values())}
        for ref, tag in ((base, "vs_baseline"), (full, "vs_llm_reads")):
            if k != ref:
                m, lo, hi = boot_ci([R[k][t] - R[ref][t] for t in ids])
                row[tag] = {"gain": m, "ci": [lo, hi]}
        if k != base:
            b = sum(A[k][t] > A[base][t] for t in ids)
            c = sum(A[k][t] < A[base][t] for t in ids)
            row["all_found_wins_losses"] = [b, c]
            row["mcnemar_p"] = float(binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0
        rows.append(row)

    # Precision check: the LLM's reads alone vs the retriever given the same tokens for each task
    used = {t: sum(tok[d] for d in traces[t]["read"] if d in tok) for t in ids}
    alone = {t: len(set(traces[t]["read"]) & gold[t]) / len(gold[t]) for t in ids}
    dense_eq = {t: len(set(fill([], ranked[t], tok, max(used[t], 1))) & gold[t]) / len(gold[t]) for t in ids}
    eq_gain = boot_ci([alone[t] - dense_eq[t] for t in ids])

    f = lambda g: f"{g['gain']:+.3f} ({g['ci'][0]:+.3f} to {g['ci'][1]:+.3f})"  # noqa: E731
    L = [f"# Where the search loop's gain comes from ({len(ids)} tasks, {BUDGET:,}-token budget, {a.retriever} backfill)", "",
         f"| Selection read first, then {a.retriever} backfill | Recall within 16k | All required docs | Gain vs baseline (95% CI) | Gain vs LLM reads (95% CI) | All-found wins/losses vs baseline (McNemar p) |",
         "| --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        L.append(f"| {r['system']} | {r['recall']:.3f} | {r['all_found'] * 100:.0f}% | {f(r['vs_baseline']) if 'vs_baseline' in r else '-'} | "
                 f"{f(r['vs_llm_reads']) if 'vs_llm_reads' in r else '-'} | "
                 + (f"{r['all_found_wins_losses'][0]}/{r['all_found_wins_losses'][1]} (p={r['mcnemar_p']:.3f})" if 'mcnemar_p' in r else '-') + " |")
    others = [r for r in rows if r["system"] not in (base, full)]
    beats_all = all(r["vs_llm_reads"]["ci"][1] < 0 for r in others)
    best = max(others, key=lambda r: r["recall"])
    L += ["", f"Same tokens, no backfill: the LLM's reads alone reach recall {st.mean(alone.values()):.3f}; {a.retriever} retrieval given the same tokens "
          f"for each task (mean {st.mean(used.values()):,.0f}) reaches {st.mean(dense_eq.values()):.3f}; difference {eq_gain[0]:+.3f} "
          f"(95% CI {eq_gain[1]:+.3f} to {eq_gain[2]:+.3f}).", "",
          "Verdict: " + ("the LLM's reading choices drive the gain: every variant without them is significantly below 'LLM reads + backfill'."
                         if beats_all else
                         f"the LLM's reading choices are not clearly better than every simpler variant; the closest is '{best['system']}' "
                         f"({f(best['vs_llm_reads'])} vs LLM reads).")]
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "search_loop_ablation.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (a.out / "search_loop_ablation.json").write_text(json.dumps({"rows": rows, "equal_tokens": {
        "llm_reads_alone": st.mean(alone.values()), "dense_same_tokens": st.mean(dense_eq.values()),
        "gain": eq_gain[0], "ci": [eq_gain[1], eq_gain[2]], "mean_tokens": st.mean(used.values())}}, indent=2), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
