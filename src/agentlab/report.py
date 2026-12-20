"""Collect every run into one comparison table and an accuracy-vs-cost chart."""

from __future__ import annotations

import json
from pathlib import Path


def collect(runs_dir: Path) -> list[dict]:
    rows = []
    for f in sorted(runs_dir.glob("*/run.json")):
        meta = json.loads(f.read_text())
        m = meta.get("metrics")
        if not m:
            continue
        exp, serving = meta["experiment"], meta["experiment"]["serving"]
        peak = max((g["peak_mem_gib"] for g in meta.get("gpu", {}).values()), default=None)
        rows.append({
            "run": f.parent.name,
            "model": exp["agent"]["model"].split("/", 1)[-1],
            "engine": serving["engine"],
            "precision": serving["precision"],
            "gpu": serving["gpu"],
            "domain": exp["domain"],
            "n": m["n_simulations"],
            "pass^1": m.get("pass^1"),
            "tok_s": m.get("agent_decode_tok_per_s"),
            "turn_s": m.get("mean_duration_s"),
            "peak_gib": peak,
            "usd_per_conv": m.get("gpu_cost_per_conversation_usd") or m.get("api_cost_per_conversation_usd"),
        })
    return rows


def table(rows: list[dict]) -> str:
    cols = ["model", "engine", "precision", "gpu", "domain", "n", "pass^1", "tok_s", "turn_s", "peak_gib",
            "usd_per_conv"]
    head = ["Model", "Engine", "Precision", "GPU", "Domain", "Conversations", "pass^1", "Decode tok/s",
            "s / conversation", "Peak GPU GiB", "$ / conversation"]
    lines = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    for r in sorted(rows, key=lambda r: (r["domain"], -(r["pass^1"] or 0))):
        lines.append("| " + " | ".join("-" if r[c] is None else str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def chart(rows: list[dict], path: Path) -> Path | None:
    pts = [r for r in rows if r["pass^1"] is not None and r["usd_per_conv"]]
    if not pts:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=150)
    for r in pts:
        ax.scatter(r["usd_per_conv"], r["pass^1"], s=40 + 20 * (r["peak_gib"] or 1), alpha=0.75)
        ax.annotate(f"{r['model']} {r['precision']} {r['engine']}", (r["usd_per_conv"], r["pass^1"]),
                    fontsize=7, xytext=(5, 3), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("GPU cost per conversation (USD, log scale)")
    ax.set_ylabel("Task success (pass^1)")
    ax.set_title("Accuracy vs cost per conversation (marker size = peak GPU memory)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    return path


def write_report(runs_dir: Path, out: Path) -> str:
    rows = collect(runs_dir)
    md = "# Results\n\n" + (table(rows) if rows else "_no runs yet_") + "\n"
    out.mkdir(parents=True, exist_ok=True)
    if chart(rows, out / "accuracy_vs_cost.png"):
        md += "\n![Accuracy vs cost](accuracy_vs_cost.png)\n"
    (out / "summary.md").write_text(md)
    return md
