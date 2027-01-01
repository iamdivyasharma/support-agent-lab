"""MCP server, A2A agents and orchestrator on a tiny knowledge base, CPU only (no model downloads)."""

import asyncio
import json
import re
import socket
import threading
import time

import pytest

pytest.importorskip("mcp")
pytest.importorskip("a2a")

from agentlab.rag.data import Doc
from agentlab.rag.retrievers import BM25
from agentlab.serve.agent import DirectTools, MCPTools, ResearchAgent
from agentlab.serve.kb import KBError, KnowledgeBase
from agentlab.serve.mcp_server import build_server
from agentlab.serve.orchestrator import LocalAgent, Orchestrator
from agentlab.serve.specialists import GENERALIST, OWNER, SPECIALISTS

DOCS = [Doc(f"doc_credit_cards_gold_card_{i:03d}", f"Gold card {t}", f"gold card {t} rules") for i, t in
        enumerate(["overview", "annual fee", "cash back", "interest"], 1)]
DOCS += [Doc(f"doc_credit_cards_silver_card_{i:03d}", f"Silver card {t}", f"silver card {t}") for i, t in enumerate(["overview", "fees"], 1)]
DOCS += [Doc(f"doc_savings_accounts_high_yield_{i:03d}", f"High yield savings {t}", f"savings {t} interest rate") for i, t in
         enumerate(["overview", "interest rate", "withdrawals"], 1)]
DOCS += [Doc(f"doc_bank_accounts_{t}_{i:03d}", f"Bank rules: {t}", f"{t} policy for every account") for i, t in
         enumerate(["disputes", "closing", "identity"], 1)]


@pytest.fixture(scope="module")
def kb():
    return KnowledgeBase.build(DOCS, BM25(DOCS))


def run(coro):
    return asyncio.run(coro)


def test_kb_rejects_bad_input_with_actionable_messages(kb):
    assert kb.search("gold card annual fee", 2)[0]["id"] == "doc_credit_cards_gold_card_002"
    assert {h["category"] for h in kb.search("interest", 10, ["savings_accounts"])} == {"savings_accounts"}
    assert kb.search("interest", 10, ["everyone_pay"]) == [] and kb.list_products("everyone_pay") == []  # known area, no documents
    assert [h["id"] for h in kb.list_products("credit_cards")] == ["doc_credit_cards_gold_card_001", "doc_credit_cards_silver_card_001"]
    for call, msg in [(lambda: kb.search(" "), "query is empty"), (lambda: kb.search("fee", 0), "k must be"),
                      (lambda: kb.search("fee", 3, ["cars"]), "unknown categories"), (lambda: kb.list_products("cars"), "unknown category"),
                      (lambda: kb.read([]), "ids is empty"), (lambda: kb.read(["x"] * 9), "at most 8"), (lambda: kb.read(["doc_no"]), "unknown document ids")]:
        with pytest.raises(KBError, match=msg):
            call()


def test_every_category_has_exactly_one_specialist():
    from agentlab.rag.strategies import CATEGORIES

    assert set(OWNER) == set(CATEGORIES) and set(GENERALIST.categories) == set(CATEGORIES)


def test_mcp_tools_match_direct_calls_and_return_tool_errors(kb):
    srv = build_server(kb)
    direct, mcp = DirectTools(kb), MCPTools(srv)

    async def go():
        from mcp import Client

        async with mcp.session():
            assert await mcp.search("gold card fee", 5) == await direct.search("gold card fee", 5)
            assert await mcp.search("fee", 5, ["credit_cards"]) == await direct.search("fee", 5, ["credit_cards"])
            assert await mcp.list_products("savings_accounts") == await direct.list_products("savings_accounts")
            assert await mcp.read(["doc_bank_accounts_disputes_001"]) == await direct.read(["doc_bank_accounts_disputes_001"])
        async with Client(srv) as c:
            names = {t.name for t in (await c.list_tools()).tools}
            assert names == {"search_policies", "list_products", "read_documents"}
            r = await c.call_tool("list_products", {"category": "cars"})
            assert r.is_error and "valid categories" in r.content[0].text

    run(go())


def test_rule_agent_gives_the_same_reading_list_through_mcp(kb):
    spec = SPECIALISTS["cards"]

    async def go():
        a = await ResearchAgent(spec, DirectTools(kb)).research("gold card annual fee and cash back", 60)
        b = await ResearchAgent(spec, MCPTools(build_server(kb))).research("gold card annual fee and cash back", 60)
        return a, b

    a, b = run(go())
    assert a.documents == b.documents and a.tokens == b.tokens <= 60
    assert all(d["category"] in spec.categories for d in a.documents)


def scripted_llm(log):
    """A stand-in model: search, read what came back (plus one bad id), say done twice (the first is pushed back)."""

    async def llm(messages):
        last = messages[-1]["content"]
        log.append(last)
        if "First action" in last:
            return '{"action": "search", "query": "gold card fees"}'
        if last.startswith("Results for"):
            return json.dumps({"action": "read", "ids": [*re.findall(r"- (doc_\w+):", last)[:3], "doc_missing"]})
        return '{"action": "done"}'

    return llm


def test_llm_agent_loop_reports_tool_errors_pushes_back_and_backfills(kb):
    log = []
    res = run(ResearchAgent(SPECIALISTS["cards"], DirectTools(kb), "llm", scripted_llm(log)).research("fees on my gold card", 10_000))
    assert [s["action"] for s in res.steps] == ["search", "read", "done", "done"]
    assert "unknown document ids: doc_missing" in log[2]  # the tool's message reached the model
    assert "Most cases need" in log[3]  # early done was pushed back once
    assert {d["category"] for d in res.documents} <= {"credit_cards", "business_credit_cards"}
    assert len(res.documents) == 6  # backfill read the rest of the cards area


def test_orchestrator_routes_merges_within_budget_and_llm_router_falls_back(kb):
    agents = [LocalAgent(ResearchAgent(s, DirectTools(kb))) for s in SPECIALISTS.values()]
    orch = Orchestrator(agents, DirectTools(kb), budget=80)
    out = run(orch.handle("close my account and dispute the gold card annual fee"))
    assert out["tokens"] <= 80 and len({d["id"] for d in out["documents"]}) == len(out["documents"])
    assert set(out["agents"]) <= set(SPECIALISTS) and 1 <= len(out["agents"]) <= 3

    async def bad_router(messages):
        return "I think cards"

    async def good_router(messages):
        assert "bank_policies" in messages[0]["content"]  # the model sees the agent cards
        return '{"agents": ["bank_policies", "nobody"]}'

    case = "close my account"
    rules = run(Orchestrator(agents, DirectTools(kb)).route(case))
    assert run(Orchestrator(agents, DirectTools(kb), "llm", bad_router).route(case)) == rules
    assert run(Orchestrator(agents, DirectTools(kb), "llm", good_router).route(case)) == ["bank_policies"]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_agents_over_real_http_a2a_and_mcp_match_in_process(kb):
    import uvicorn

    from agentlab.serve.a2a_agent import build_app
    from agentlab.serve.orchestrator import A2AAgent

    def serve(app, port):
        s = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
        threading.Thread(target=s.run, daemon=True).start()
        return s

    mport = free_port()
    servers = [serve(build_server(kb).streamable_http_app(stateless_http=True, json_response=True), mport)]
    urls = []
    for spec in SPECIALISTS.values():
        p = free_port()
        servers.append(serve(build_app(ResearchAgent(spec, MCPTools(f"http://127.0.0.1:{mport}/mcp")), f"http://127.0.0.1:{p}"), p))
        urls.append(f"http://127.0.0.1:{p}")
    time.sleep(2)
    case = "what is the gold card annual fee and how do I dispute a charge"

    async def go():
        agents = [await A2AAgent.discover(u) for u in urls]
        assert {a.key for a in agents} == set(SPECIALISTS)
        assert set(next(a for a in agents if a.key == "cards").categories) == {"credit_cards", "business_credit_cards"}
        remote = await Orchestrator(agents, MCPTools(f"http://127.0.0.1:{mport}/mcp"), budget=120).handle(case)
        local = await Orchestrator([LocalAgent(ResearchAgent(s, DirectTools(kb))) for s in SPECIALISTS.values()],
                                   DirectTools(kb), budget=120).handle(case)
        for a in agents:
            await a.close()
        return remote, local

    try:
        remote, local = run(go())
    finally:
        for s in servers:
            s.should_exit = True
    assert [d["id"] for d in remote["documents"]] == [d["id"] for d in local["documents"]]
    assert remote["agents"] == local["agents"] and remote["tokens"] == local["tokens"]
