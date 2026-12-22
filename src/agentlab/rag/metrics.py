"""Retrieval metrics, per query then averaged.

recall@k       share of a task's required documents found in the top k
all_found@k    1 if every required document is in the top k: what an agent actually needs, since
               one missing policy can change the answer
ndcg@10        rank-aware quality with binary relevance
mrr            1 / rank of the first relevant document
"""

from __future__ import annotations

import math

import numpy as np


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    return len(set(ranked[:k]) & relevant) / len(relevant)


def all_found_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    return float(relevant <= set(ranked[:k]))


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int = 10) -> float:
    dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(ranked[:k]) if d in relevant)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    return dcg / ideal if ideal else 0.0


def mrr(ranked: list[str], relevant: set[str]) -> float:
    return next((1 / (i + 1) for i, d in enumerate(ranked) if d in relevant), 0.0)


def depth_to_find_all(ranked: list[str], relevant: set[str]) -> int | None:
    """How deep the agent must read to see every required document (None if some never appear)."""
    pos = [ranked.index(d) + 1 for d in relevant if d in ranked]
    return max(pos) if len(pos) == len(relevant) else None


def evaluate(rankings: list[list[str]], relevants: list[set[str]], ks=(5, 10, 20, 50)) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in ks:
        out[f"recall@{k}"] = float(np.mean([recall_at_k(r, g, k) for r, g in zip(rankings, relevants, strict=True)]))
        out[f"all_found@{k}"] = float(np.mean([all_found_at_k(r, g, k) for r, g in zip(rankings, relevants, strict=True)]))
    out["ndcg@10"] = float(np.mean([ndcg_at_k(r, g) for r, g in zip(rankings, relevants, strict=True)]))
    out["mrr"] = float(np.mean([mrr(r, g) for r, g in zip(rankings, relevants, strict=True)]))
    return out
