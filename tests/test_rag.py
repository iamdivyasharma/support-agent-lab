"""RAG evaluation: metrics against hand-computed values, retrievers on a tiny corpus, query cleaning."""

from typing import ClassVar

import numpy as np
import pytest

from agentlab.rag.data import Doc, customer_need
from agentlab.rag.metrics import all_found_at_k, depth_to_find_all, mrr, ndcg_at_k, recall_at_k
from agentlab.rag.retrievers import BM25, Dense, Hybrid, Reranked

DOCS = [Doc("card_gold", "Gold rewards card", "3% cash back, no annual fee"),
        Doc("card_plat", "Platinum card", "annual fee 95 dollars, travel points"),
        Doc("dispute", "Disputing a charge", "how to dispute a card transaction"),
        Doc("savings", "Savings account", "interest rate on savings")]


def test_metrics_by_hand():
    ranked, rel = ["a", "x", "b", "y"], {"a", "b"}
    assert recall_at_k(ranked, rel, 2) == 0.5 and recall_at_k(ranked, rel, 3) == 1.0
    assert all_found_at_k(ranked, rel, 2) == 0.0 and all_found_at_k(ranked, rel, 3) == 1.0
    assert mrr(["x", "a"], rel) == 0.5
    assert depth_to_find_all(ranked, rel) == 3 and depth_to_find_all(ranked, {"a", "z"}) is None
    assert ndcg_at_k(["a", "b"], rel) == pytest.approx(1.0)
    assert ndcg_at_k(["x", "a"], {"a"}) == pytest.approx(1 / np.log2(3))


def test_bm25_and_hybrid_rank_the_obvious_document_first():
    bm = BM25(DOCS)
    assert bm.rank(["cash back card with no annual fee"], 1)[0] == ["card_gold"]

    class Fake:  # stand-in embedder: bag of words over a fixed vocabulary
        vocab = ("cash", "fee", "dispute", "savings", "travel", "interest", "transaction", "card")
        prompts: ClassVar[dict] = {}

        def encode(self, texts, **kw):
            v = np.array([[t.lower().count(w) for w in self.vocab] for t in texts], float) + 1e-6
            return v / np.linalg.norm(v, axis=1, keepdims=True)

    dense = Dense(DOCS, encoder=Fake())
    hy = Hybrid([bm, dense])
    assert hy.rank(["dispute a card transaction"], 1)[0] == ["dispute"]
    rr = Reranked(hy, DOCS, scorer=lambda pairs: [("interest" in d) * 1.0 for _, d in pairs], depth=4)
    assert rr.rank(["anything"], 1)[0] == ["savings"]


def test_customer_need_drops_simulator_directions():
    s = ("You are playing the role of a customer. You want a card with cash back. "
         "ONLY MENTION THIS if you are asked. If nothing fits, end the conversation.")
    assert customer_need(s) == "You want a card with cash back."


def test_rewrite_parsing_and_multi_query_fusion():
    from agentlab.rag.rewrite import multi_query_rank, parse_queries, rewrite_queries

    assert parse_queries('Sure: ["gold card fees", "dispute a charge"]', 3) == ["gold card fees", "dispute a charge"]
    assert parse_queries("1. gold card annual fee\n2. how to dispute a charge", 3) == ["gold card annual fee", "how to dispute a charge"]
    qs = rewrite_queries(["need"], generate=lambda ps: ['["cash back card no fee", "savings interest rate"]'])
    ranked = multi_query_rank(BM25(DOCS), qs, 2)[0]
    assert set(ranked) == {"card_gold", "savings"}


def test_request_only_keeps_the_need():
    from agentlab.rag.data import request_only

    t = "Your character is Sarah, a consultant who loves travel. You're looking for a card with no annual fee."
    assert request_only(t) == "You're looking for a card with no annual fee."


def test_catalog_and_strategies():
    from agentlab.rag.strategies import Catalog, interleave, need_sentences, parse_id, rrf

    assert parse_id("doc_credit_cards_gold_rewards_card_003") == ("credit_cards", "gold_rewards_card", 3)
    assert parse_id("doc_business_credit_cards_business_gold_rewards_card_001")[0] == "business_credit_cards"
    docs = [Doc("doc_credit_cards_gold_rewards_card_002", "Gold fees", ""), Doc("doc_credit_cards_gold_rewards_card_001", "Gold", ""),
            Doc("doc_credit_cards_silver_rewards_card_001", "Silver", ""), Doc("doc_savings_accounts_gold_account_001", "Sav", "")]
    cat = Catalog(docs)
    assert sorted(cat.overviews("credit_cards")) == ["doc_credit_cards_gold_rewards_card_001", "doc_credit_cards_silver_rewards_card_001"]
    assert cat.category_of(["doc_credit_cards_gold_rewards_card_002", "doc_savings_accounts_gold_account_001",
                            "doc_credit_cards_silver_rewards_card_001"]) == "credit_cards"
    assert interleave(["a", "b"], ["b", "c"], k=5) == ["a", "b", "c"]
    assert rrf([["a", "b"], ["b", "c"]], 3)[0] == "b"
    assert need_sentences("I am Sam. You want a card with no annual fee. Thanks.") == ["You want a card with no annual fee."]


def test_search_loop_with_a_scripted_llm():
    from agentlab.rag.search_loop import SearchEnv, parse_action, run_loop
    from agentlab.rag.strategies import Catalog

    docs = [Doc("doc_credit_cards_gold_rewards_card_001", "Gold Rewards Card", "3% cash back, no annual fee"),
            Doc("doc_credit_cards_silver_rewards_card_001", "Silver Rewards Card", "2% cash back"),
            Doc("doc_savings_accounts_gold_account_001", "Gold Savings", "interest")]
    env = SearchEnv(docs, BM25(docs), Catalog(docs), budget=10_000)
    script = iter([['{"action": "search", "query": "cash back card no annual fee"}'],
                   ['{"action": "list_products", "category": "credit_cards"}'],
                   ['{"action": "read", "ids": ["doc_credit_cards_gold_rewards_card_001", "doc_credit_cards_silver_rewards_card_001", "nope"]}'],
                   ['not json'], ['{"action": "done"}'], ['{"action": "done"}']])
    seen = []

    def fake(convs):
        seen.append(convs[0][-1]["content"])
        return next(script)

    ep = run_loop(env, {"t1": "Wants a cash back card."}, fake, max_steps=8)[0]
    assert ep.done and ep.read == ["doc_credit_cards_gold_rewards_card_001", "doc_credit_cards_silver_rewards_card_001"]
    assert "Gold Rewards Card" in seen[1] and "Products in credit_cards" in seen[2] and "Invalid action" in seen[4]
    assert "Most cases need" in seen[5]  # v2: one pushback on a done below half the budget, the second done ends it
    assert parse_action('Sure! {"action": "done"} ok') == {"action": "done"}
