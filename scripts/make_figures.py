"""Figures for the README, from results/rag/*.json.

    python scripts/make_figures.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, GRAY, INK, INK2, GRID = "#257de0", "#b4b4b4", "#191919", "#666666", "#e6e6e6"
R = Path("results/rag")
OUT = R / "figures"


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK, length=0)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)


def retrievers():
    rows = {r["system"]: r for r in json.loads((R / "rag_eval.json").read_text())["results"]}
    pick = [("BM25 (keyword)", "bm25 [full]"), ("Dense + LLM-rewritten queries", "dense:Qwen3-Embedding-0.6B [rewrite]"),
            ("Hybrid + reranker", "hybrid(bm25+dense)+rerank:bge-reranker-v2-m3 [full]"),
            ("Hybrid BM25 + dense", "hybrid(bm25+dense) [full]"), ("Dense (Qwen3-Embedding-0.6B)", "dense:Qwen3-Embedding-0.6B [full]")]
    pick.sort(key=lambda x: rows[x[1]]["recall@10"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
    for ax, key, title in ((axes[0], "recall@10", "Recall@10"), (axes[1], "mrr", "MRR (rank of the first needed policy)")):
        vals = [rows[k][key] for _, k in pick]
        ax.barh(range(len(pick)), vals, color=[BLUE if "Dense (" in n else GRAY for n, _ in pick], height=0.62)
        for i, v in enumerate(vals):
            ax.text(v + 0.01, i, f"{v:.2f}", va="center", color=INK, fontsize=9)
        ax.set_yticks(range(len(pick)), [n for n, _ in pick])
        ax.set_xlim(0, 1)
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        style(ax)
    fig.suptitle("Retrieving policies for 97 banking support tasks (698 documents): plain dense retrieval wins; "
                 "hybrid, reranking and query rewriting all hurt", color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "retrievers.png", dpi=150)


def gains():
    base = {r["system"]: r for r in json.loads((R / "search_loop_vs_baseline.json").read_text())}
    abl = {r["system"]: r for r in json.loads((R / "search_loop_ablation.json").read_text())["rows"]}
    rows = [("LLM search loop only (no backfill)", base["LLM search loop only"]["recall_gain"], base["LLM search loop only"]["recall_gain_95ci"]),
            ("Rule-picked category overviews + backfill", abl["rule catalog + backfill (no LLM)"]["vs_baseline"]["gain"], abl["rule catalog + backfill (no LLM)"]["vs_baseline"]["ci"]),
            ("LLM's search-query hits + backfill", abl["LLM search hits + backfill"]["vs_baseline"]["gain"], abl["LLM search hits + backfill"]["vs_baseline"]["ci"]),
            ("LLM-chosen category overviews + backfill", abl["LLM categories + backfill"]["vs_baseline"]["gain"], abl["LLM categories + backfill"]["vs_baseline"]["ci"]),
            ("LLM search loop + dense backfill", base["LLM search loop + dense backfill"]["recall_gain"], base["LLM search loop + dense backfill"]["recall_gain_95ci"])]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for i, (_name, g, (lo, hi)) in enumerate(rows):
        color = BLUE if lo > 0 else GRAY
        ax.plot([lo, hi], [i, i], color=color, linewidth=2)
        ax.plot(g, i, "o", color=color, markersize=9, markeredgecolor="white", markeredgewidth=2)
        ax.text(hi + 0.008, i, f"{g:+.3f}", va="center", color=INK, fontsize=9)
    ax.axvline(0, color=INK2, linewidth=1)
    ax.set_yticks(range(len(rows)), [n for n, _, _ in rows])
    ax.set_xlabel("recall gain over the dense baseline (0.562), same 16k-token budget, 95% CI", color=INK2)
    ax.set_xlim(-0.26, 0.2)
    style(ax)
    fig.suptitle("Where the search loop's recall gain comes from: the LLM choosing product categories\n"
                 "(blue: 95% CI above zero)", color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "search_loop_gain.png", dpi=150)


def multiagent():
    """Recall of each system in every multi-agent configuration that has results."""
    runs = sorted(Path("results/serve").glob("multiagent_eval_*.json"))
    if not runs:
        return
    names = [("single_shot", "Single-shot retrieval"), ("single_agent", "Single generalist agent"),
             ("multi_agent", "Multi-agent (orchestrator + specialists)"), ("multi_oracle", "Multi-agent, perfect routing")]
    labels = {"bm25_rules_rules": "BM25, rule agents (CPU)", "dense_rules_rules": "Dense, rule agents",
              "dense_llm_rules": "Dense, LLM agents, rule router", "dense_llm_llm": "Dense, LLM agents, LLM router"}
    order = ["dense_llm_llm", "dense_llm_rules", "dense_rules_rules", "bm25_rules_rules"]
    color = {"dense_llm_llm": "#257de0", "dense_llm_rules": "#00b894", "dense_rules_rules": "#f47230", "bm25_rules_rules": "#b4b4b4"}
    data = [(p.stem.removeprefix("multiagent_eval_"), json.loads(p.read_text())["summary"]) for p in runs]
    data.sort(key=lambda d: order.index(d[0]) if d[0] in order else 99)
    fig, ax = plt.subplots(figsize=(10, 1.6 + 0.55 * len(names) * max(1, len(data)) / 2))
    h = 0.8 / len(data)
    for j, (tag, summ) in enumerate(data):
        ys = [i + (j - (len(data) - 1) / 2) * h for i in range(len(names))]
        vals = [summ[k]["recall"] for k, _ in names]
        ax.barh(ys, vals, height=h * 0.9, color=color.get(tag, "#b4b4b4"), label=labels.get(tag, tag))
        for y, v in zip(ys, vals, strict=True):
            ax.text(v + 0.005, y, f"{v:.3f}", va="center", color=INK, fontsize=8)
    ax.set_yticks(range(len(names)), [n for _, n in names])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("recall of required policies within a 16k-token reading budget (97 cases)", color=INK2)
    style(ax)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, fontsize=8)
    fig.suptitle("Multi-agent system over MCP + A2A vs a single agent (blue: the main system)", color=INK, fontsize=12,
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "multiagent.png", dpi=150)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    retrievers()
    gains()
    multiagent()
