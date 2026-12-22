"""Multi-search strategies for the agent, evaluated offline against the tasks' required documents.

A single retrieval cannot cover tasks that need ~10 policies across several products. These
strategies imitate what an agent can do with cheap tools, with no LLM in the loop:

- single:     one dense search on the customer's situation (the best single-shot result so far)
- per_need:   one search per sentence in which the customer states a need, fused with RRF
- catalog:    single + a "list products in this category" tool: find the category the top results
              belong to, then add each product's overview document
- per_need+catalog: both
Each strategy returns an ordered reading list; metrics and token budgets are computed on it.
"""

from __future__ import annotations

import re
from collections import Counter

from agentlab.rag.data import NEED, Doc

CATEGORIES = (  # top-level product families of the knowledge base, longest first for prefix matching
    "business_checking_accounts", "business_credit_cards", "business_savings_accounts", "personal_subscriptions",
    "buy_now_pay_later", "checking_accounts", "customer_support", "savings_accounts", "bank_accounts",
    "credit_cards", "everyone_pay",
)


def parse_id(doc_id: str) -> tuple[str, str, int]:
    """doc_credit_cards_gold_rewards_card_001 -> ('credit_cards', 'gold_rewards_card', 1)."""
    body, num = doc_id.removeprefix("doc_").rsplit("_", 1)
    cat = next((c for c in CATEGORIES if body.startswith(c + "_")), body.split("_")[0])
    return cat, body[len(cat) + 1:], int(num) if num.isdigit() else 0


class Catalog:
    """The structured lookup an agent would get as a tool: products per category, and each product's overview."""

    def __init__(self, docs: list[Doc]) -> None:
        self.products: dict[str, dict[str, str]] = {}
        for d in docs:
            cat, prod, num = parse_id(d.id)
            cur = self.products.setdefault(cat, {}).get(prod)
            if cur is None or parse_id(cur)[2] > num:
                self.products[cat][prod] = d.id  # lowest-numbered document = the product's overview

    def overviews(self, category: str) -> list[str]:
        return list(self.products.get(category, {}).values())

    def category_of(self, ranked: list[str], top: int = 5) -> str:
        return Counter(parse_id(d)[0] for d in ranked[:top]).most_common(1)[0][0]


def need_sentences(text: str, max_queries: int = 6) -> list[str]:
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if NEED.search(s)]
    return sents[:max_queries] or [text]


def rrf(runs: list[list[str]], k: int, c: int = 60) -> list[str]:
    score: dict[str, float] = {}
    for run in runs:
        for pos, d in enumerate(run):
            score[d] = score.get(d, 0.0) + 1.0 / (c + pos + 1)
    return sorted(score, key=score.get, reverse=True)[:k]


def interleave(*lists: list[str], k: int) -> list[str]:
    """Merge reading lists turn by turn, skipping duplicates (the agent reads one result from each)."""
    out, seen = [], set()
    for i in range(max(map(len, lists), default=0)):
        for lst in lists:
            if i < len(lst) and lst[i] not in seen:
                seen.add(lst[i])
                out.append(lst[i])
    return out[:k]


def run_strategies(retriever, catalog: Catalog, queries: list[str], depth: int = 100) -> dict[str, list[list[str]]]:
    single = retriever.rank(queries, depth)
    sub = [need_sentences(q) for q in queries]
    flat = retriever.rank([s for qs in sub for s in qs], depth)
    per_need, i = [], 0
    for qs in sub:
        per_need.append(rrf(flat[i:i + len(qs)], depth))
        i += len(qs)
    cat_single = [interleave(r, catalog.overviews(catalog.category_of(r)), k=depth) for r in single]
    cat_need = [interleave(r, catalog.overviews(catalog.category_of(r)), k=depth) for r in per_need]
    return {"single": single, "per_need": per_need, "catalog": cat_single, "per_need+catalog": cat_need}
