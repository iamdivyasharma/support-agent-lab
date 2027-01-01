"""Evaluate the multi-agent system end to end over real HTTP: MCP server + A2A specialist agents + orchestrator.

    # CPU, no LLM (BM25, rule-based agents): checks protocols, routing and parity
    python scripts/multiagent_eval.py --tau2-data /path/to/tau2-bench/data
    # GPU (the showcase): dense retriever, LLM agents and LLM router on a vLLM OpenAI-compatible server
    python scripts/multiagent_eval.py --tau2-data ... --retriever dense --policy llm --router llm \
        --llm-url http://127.0.0.1:8000 --llm-model Qwen/Qwen3-4B-Instruct-2507

Systems, all with the same 16,000-token reading budget on the 97 banking_knowledge tasks:
    single_shot      one search of the case, read top results (the published baseline when the retriever is dense)
    single_agent     one generalist agent (A2A) using MCP tools, then backfill
    multi_agent      orchestrator routes to specialist agents (A2A, in parallel), merges, backfills
    multi_oracle     the same with routing taken from the answer key: what perfect routing would add
Also: MCP parity (identical results to direct calls), A2A parity (identical to in-process agents, rule policy),
bad-input handling for every tool, routing accuracy, and latency per layer (P50/P95/P99).
Writes results/serve/multiagent_eval.{md,json} and per-task records.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics as st
import threading
import time
from pathlib import Path

import uvicorn

from agentlab.rag.data import load_queries
from agentlab.rag.strategies import parse_id
from agentlab.serve.a2a_agent import build_app
from agentlab.serve.agent import DirectTools, MCPTools, ResearchAgent, openai_chat
from agentlab.serve.mcp_server import build_server, load_kb
from agentlab.serve.orchestrator import A2AAgent, LocalAgent, Orchestrator
from agentlab.serve.specialists import GENERALIST, OWNER, SPECIALISTS


def serve(app, port: int) -> None:
    s = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", timeout_keep_alive=30))
    threading.Thread(target=s.run, daemon=True).start()


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, round(q * (len(xs) - 1)))] if xs else float("nan")


def lat(xs: list[float]) -> dict:
    return {"p50_ms": 1000 * pct(xs, 0.5), "p95_ms": 1000 * pct(xs, 0.95), "p99_ms": 1000 * pct(xs, 0.99), "n": len(xs)}


def boot(diff: list[float], reps: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    rng, n = random.Random(seed), len(diff)
    b = sorted(sum(rng.choice(diff) for _ in range(n)) / n for _ in range(reps))
    return sum(diff) / n, b[int(0.025 * reps)], b[int(0.975 * reps) - 1]


class Oracle(Orchestrator):
    gold: dict = None

    async def route(self, case: str) -> list[str]:
        return self.gold[case]


async def parity_mcp(kb, mcp: MCPTools, queries) -> dict:
    direct, same, total = DirectTools(kb), 0, 0
    async with mcp.session():
        for q in queries:
            for cats in [None, *[list(s.categories) for s in SPECIALISTS.values()]]:
                a, b = await direct.search(q.text, 20, cats), await mcp.search(q.text, 20, cats)
                same += [h["id"] for h in a] == [h["id"] for h in b]
                total += 1
        for c in kb.categories():
            same += [h["id"] for h in await direct.list_products(c)] == [h["id"] for h in await mcp.list_products(c)]
            total += 1
        ids = [d.id for d in kb.docs[:8]]
        same += await direct.read(ids) == await mcp.read(ids)
        total += 1
    return {"identical": same, "checked": total}


BAD = [("search_policies", {"query": ""}, "query is empty"), ("search_policies", {"query": "fee", "k": 0}, "k must be"),
       ("search_policies", {"query": "fee", "k": 1000}, "k must be"),
       ("search_policies", {"query": "fee", "categories": ["cars"]}, "unknown categories"),
       ("search_policies", {"query": "fee", "k": "many"}, "valid integer"),
       ("list_products", {"category": "cars"}, "unknown category"), ("read_documents", {"ids": []}, "ids is empty"),
       ("read_documents", {"ids": ["doc_x"] * 9}, "at most 8"), ("read_documents", {"ids": ["doc_nope"]}, "unknown document ids")]


async def robustness(url: str) -> list[dict]:
    from mcp import Client

    out = []
    async with Client(url) as c:
        for tool, args, expect in BAD:
            r = await c.call_tool(tool, args)
            text = r.content[0].text if r.content else ""
            out.append({"tool": tool, "args": args, "error": bool(r.is_error), "helpful": expect in text, "message": text[:160]})
    return out


async def run_system(orch, queries, concurrency: int) -> tuple[list[dict], float]:
    sem = asyncio.Semaphore(concurrency)

    async def one(q):
        async with sem:
            return q, await orch.handle(q.text)

    t = time.perf_counter()
    pairs = await asyncio.gather(*(one(q) for q in queries))
    wall = time.perf_counter() - t
    recs = []
    for q, out in pairs:
        ids = {d["id"] for d in out["documents"]}
        recs.append({"task": q.task_id, "recall": len(ids & q.relevant) / len(q.relevant), "all_found": float(q.relevant <= ids),
                     "ids": [d["id"] for d in out["documents"]], "docs": len(out["documents"]), "tokens": out["tokens"], "agents": out["agents"],
                     "backfilled": out["backfilled"], "seconds": out["seconds"], "per_agent": out["per_agent"]})
    return recs, wall


def single_shot(kb, queries, budget: int) -> list[dict]:
    recs = []
    for q in queries:
        tok, ids = 0, set()
        for h in kb.search(q.text, 100):
            if tok + h["tokens"] <= budget:
                ids.add(h["id"])
                tok += h["tokens"]
        recs.append({"task": q.task_id, "recall": len(ids & q.relevant) / len(q.relevant), "all_found": float(q.relevant <= ids)})
    return recs


async def main_async(a) -> None:
    kb = load_kb(a.tau2_data, a.retriever, a.embedder)
    queries = load_queries(a.tau2_data)[: a.limit or None]
    gold_agents = {q.text: sorted({OWNER[parse_id(i)[0]] for i in q.relevant}) for q in queries}
    serve(build_server(kb).streamable_http_app(stateless_http=True, json_response=True), a.port)
    mcp_url = f"http://127.0.0.1:{a.port}/mcp"
    llm = openai_chat(a.llm_url, a.llm_model) if (a.policy == "llm" or a.router == "llm") else None
    agent_tools, urls = {}, {}
    for i, spec in enumerate([*SPECIALISTS.values(), GENERALIST]):
        port = a.port + 10 + i
        agent_tools[spec.key] = MCPTools(mcp_url)
        serve(build_app(ResearchAgent(spec, agent_tools[spec.key], a.policy, llm if a.policy == "llm" else None),
                        f"http://127.0.0.1:{port}"), port)
        urls[spec.key] = f"http://127.0.0.1:{port}"
    await asyncio.sleep(3)

    t = time.perf_counter()
    agents = {k: await A2AAgent.discover(u) for k, u in urls.items()}
    discovery_s = time.perf_counter() - t
    specialists = [agents[k] for k in SPECIALISTS]
    orch_tools = MCPTools(mcp_url)
    router_llm = llm if a.router == "llm" else None
    systems = {"single_agent": Orchestrator([agents["generalist"]], orch_tools, budget=a.budget),
               "multi_agent": Orchestrator(specialists, orch_tools, a.router, router_llm, a.budget)}
    oracle = Oracle(specialists, orch_tools, budget=a.budget)
    oracle.gold = gold_agents
    systems["multi_oracle"] = oracle

    report = {"settings": vars(a) | {"tasks": len(queries)}, "discovery_seconds": discovery_s,
              "cards": {k: {"name": x.card.name, "categories": x.categories} for k, x in agents.items()}}
    print("parity and robustness checks...", flush=True)
    report["mcp_parity"] = await parity_mcp(kb, MCPTools(mcp_url), queries)
    report["robustness"] = await robustness(mcp_url)
    results = {"single_shot": single_shot(kb, queries, a.budget)}
    walls = {}
    for name, orch in systems.items():
        print(f"running {name}...", flush=True)
        results[name], walls[name] = await run_system(orch, queries, a.concurrency)
    if a.policy == "rules" and a.router == "rules":  # deterministic: the A2A + MCP path must equal in-process agents
        local = Orchestrator([LocalAgent(ResearchAgent(s, DirectTools(kb))) for s in SPECIALISTS.values()], DirectTools(kb),
                             budget=a.budget)
        same = 0
        for q, r in zip(queries, results["multi_agent"], strict=True):
            same += [d["id"] for d in (await local.handle(q.text))["documents"]] == r["ids"]
        report["a2a_parity"] = {"identical": same, "checked": len(queries)}

    # routing accuracy against the answer key
    rt = [(set(r["agents"]), set(gold_agents[q.text])) for q, r in zip(queries, results["multi_agent"], strict=True)]
    report["routing"] = {"recall": st.mean(len(p & g) / len(g) for p, g in rt), "precision": st.mean(len(p & g) / len(p) for p, g in rt),
                         "exact": st.mean(float(p == g) for p, g in rt), "agents_called": st.mean(len(p) for p, _ in rt),
                         "agents_needed": st.mean(len(g) for _, g in rt)}
    summary = {}
    for name, recs in results.items():
        s = {"recall": st.mean(r["recall"] for r in recs), "all_found": st.mean(r["all_found"] for r in recs)}
        if name != "single_shot":
            s |= {"docs": st.mean(r["docs"] for r in recs), "backfilled": st.mean(r["backfilled"] for r in recs),
                  "latency_total": lat([r["seconds"]["total"] for r in recs]),
                  "cases_per_minute": 60 * len(recs) / walls[name]}
            if name != "single_agent":
                par = [r["seconds"]["agents_parallel"] for r in recs]
                seq = [r["seconds"]["agents_sum"] for r in recs]
                s["parallel_speedup"] = sum(seq) / sum(par)
        summary[name] = s
    base = {r["task"]: r["recall"] for r in results["single_agent"]}
    for name in ("single_shot", "multi_agent", "multi_oracle"):
        d = [r["recall"] - base[r["task"]] for r in results[name]]
        summary[name]["recall_vs_single_agent"] = dict(zip(("gain", "ci_low", "ci_high"), boot(d), strict=True))
    calls = [c for t in [*agent_tools.values(), orch_tools] for c in t.calls]
    report["mcp_tool_latency"] = {tool: lat([s for n, s in calls if n == tool]) for tool in ("search_policies", "list_products", "read_documents")}
    report["summary"] = summary
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.retriever}_{a.policy}_{a.router}"
    (out / f"multiagent_eval_{tag}.json").write_text(json.dumps(report, indent=1, default=str))
    (out / f"multiagent_records_{tag}.json").write_text(json.dumps(results, indent=1, default=str))
    (out / f"multiagent_eval_{tag}.md").write_text(render(report, tag))
    print(render(report, tag))


def render(r: dict, tag: str) -> str:
    s, rt = r["summary"], r["routing"]
    L = [f"# Multi-agent evaluation ({tag}: retriever / agent policy / router)", "",
         f"{r['settings']['tasks']} tasks, reading budget {r['settings']['budget']:,} tokens, concurrency {r['settings']['concurrency']}, "
         "every call over real HTTP (A2A JSON-RPC between orchestrator and agents, MCP Streamable HTTP for tools).", "",
         "| System | Recall of required docs | All required found | Gain vs single agent (95% CI) | Latency P50 / P99 per case | Cases per minute |",
         "| --- | --- | --- | --- | --- | --- |"]
    names = {"single_shot": "Single-shot retrieval (no agent)", "single_agent": "Single generalist agent",
             "multi_agent": "Multi-agent: orchestrator + specialists", "multi_oracle": "Multi-agent, perfect routing (upper bound)"}
    for k in ("single_shot", "single_agent", "multi_agent", "multi_oracle"):
        x = s[k]
        g = x.get("recall_vs_single_agent")
        gain = f"{g['gain']:+.3f} ({g['ci_low']:+.3f} to {g['ci_high']:+.3f})" if g else "-"
        latency = f"{x['latency_total']['p50_ms']:,.0f} / {x['latency_total']['p99_ms']:,.0f} ms" if "latency_total" in x else "-"
        cpm = f"{x['cases_per_minute']:,.0f}" if "cases_per_minute" in x else "-"
        L.append(f"| {names[k]} | {x['recall']:.3f} | {100 * x['all_found']:.0f}% | {gain} | {latency} | {cpm} |")
    L += ["", f"**Routing** (specialists the case needs, from the answer key): recall {rt['recall']:.2f}, precision {rt['precision']:.2f}, "
          f"exact set {100 * rt['exact']:.0f}%; {rt['agents_called']:.2f} agents called per case vs {rt['agents_needed']:.2f} needed.",
          f"**Parallel calls:** the specialists' combined work took {s['multi_agent']['parallel_speedup']:.2f}x longer than the parallel wait.",
          f"**MCP parity:** {r['mcp_parity']['identical']} of {r['mcp_parity']['checked']} searches, listings and reads identical to direct calls.",
          *([f"**A2A parity:** {r['a2a_parity']['identical']} of {r['a2a_parity']['checked']} cases give exactly the in-process agents' "
             "reading list."] if "a2a_parity" in r else []),
          f"**Bad input:** {sum(x['error'] and x['helpful'] for x in r['robustness'])} of {len(r['robustness'])} malformed tool calls "
          "returned an error naming the problem.", "", "| MCP tool | P50 | P95 | P99 | Calls |", "| --- | --- | --- | --- | --- |"]
    for tool, v in r["mcp_tool_latency"].items():
        if v["n"]:
            L.append(f"| {tool} | {v['p50_ms']:.1f} ms | {v['p95_ms']:.1f} ms | {v['p99_ms']:.1f} ms | {v['n']:,} |")
    L.append(f"\nAgent discovery (5 agent cards over HTTP): {1000 * r['discovery_seconds']:.0f} ms.")
    return "\n".join(L) + "\n"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tau2-data", required=True)
    p.add_argument("--retriever", choices=["bm25", "dense"], default="bm25")
    p.add_argument("--embedder", default="Qwen/Qwen3-Embedding-0.6B")
    p.add_argument("--policy", choices=["rules", "llm"], default="rules")
    p.add_argument("--router", choices=["rules", "llm"], default="rules")
    p.add_argument("--llm-url", default="http://127.0.0.1:8000")
    p.add_argument("--llm-model", default="Qwen/Qwen3-4B-Instruct-2507")
    p.add_argument("--budget", type=int, default=16_000)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--port", type=int, default=8801)
    p.add_argument("--out", default="results/serve")
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
