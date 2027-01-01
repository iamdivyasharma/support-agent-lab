"""Orchestrator: discover specialist agents from their A2A cards, route a case, call them in parallel, merge.

1. Discover: fetch each agent's card; its skill tags name the product areas it covers.
2. Route: which specialists does this case need?
   - rules: search the whole knowledge base once (through MCP) and call every specialist that owns at least
     `min_share` of the top 20 results (at least one, at most `max_agents`).
   - llm: the model reads the agent cards and names the specialists; falls back to rules if its reply is unusable.
3. Dispatch: call the chosen agents concurrently over A2A, splitting the reading budget between them.
4. Merge: take the agents' documents in turn (each in its own order) without duplicates; if budget is left, fill it
   from one unscoped search of the case (backfill), read through MCP.

    python -m agentlab.serve.orchestrator --agents http://127.0.0.1:9101 http://127.0.0.1:9102 ... \
        --mcp-url http://127.0.0.1:8001/mcp --case "I want a card with no annual fee and to close my savings account"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from collections import Counter
from dataclasses import dataclass, field

from agentlab.serve.a2a_agent import SKILL
from agentlab.serve.agent import Research, ResearchAgent, Tools
from agentlab.serve.specialists import OWNER, SPECIALISTS


class A2AAgent:
    """A remote agent reached over A2A; `key` and `categories` come from its card."""

    def __init__(self, card) -> None:
        self.card = card
        skill = next(s for s in card.skills if s.id == SKILL)
        self.key = next((t for t in skill.tags if t in SPECIALISTS or t == "generalist"), card.name)
        self.categories = [t for t in skill.tags if t in OWNER]
        self._client = None

    @classmethod
    async def discover(cls, url: str) -> A2AAgent:
        import httpx
        from a2a.client import A2ACardResolver

        async with httpx.AsyncClient(timeout=30) as hc:
            return cls(await A2ACardResolver(httpx_client=hc, base_url=url).get_agent_card())

    async def research(self, case: str, budget: int) -> dict:
        from a2a.client import ClientConfig, create_client
        from a2a.client.errors import A2AClientError
        from a2a.helpers import get_data_parts, new_data_message
        from a2a.types import Role, SendMessageRequest, TaskState

        if self._client is None:
            import httpx

            # drop idle connections before the server does (uvicorn closes them after 5 s by default); otherwise a
            # rarely-called agent gets its next request on a connection the server has already closed
            limits = httpx.Limits(keepalive_expiry=2.0)
            self._client = await create_client(agent=self.card, client_config=ClientConfig(
                streaming=False, httpx_client=httpx.AsyncClient(timeout=1800, limits=limits)))
        msg = new_data_message({"case": case, "budget": budget}, role=Role.ROLE_USER)
        for attempt in (1, 2):  # research is read-only, so one retry after a dropped connection is safe
            try:
                return await self._send(msg, SendMessageRequest, TaskState, get_data_parts)
            except A2AClientError:
                if attempt == 2:
                    raise
        raise RuntimeError("unreachable")

    async def _send(self, msg, SendMessageRequest, TaskState, get_data_parts) -> dict:
        async for chunk in self._client.send_message(SendMessageRequest(message=msg)):
            task = chunk.task
            if task.status.state != TaskState.TASK_STATE_COMPLETED:
                raise RuntimeError(f"{self.key} failed: {task.status}")
            data = get_data_parts(task.artifacts[0].parts)[0]
            for d in data["documents"]:
                d["tokens"] = int(d["tokens"])  # A2A data parts are protobuf Structs: numbers arrive as floats
            data["tokens"] = int(data["tokens"])
            return data
        raise RuntimeError(f"{self.key}: no response")

    async def close(self) -> None:
        if self._client is not None:
            await self._client.close()


class LocalAgent:
    """An in-process agent with the same interface (the reference for the A2A parity check)."""

    def __init__(self, agent: ResearchAgent) -> None:
        self.agent, self.key, self.categories = agent, agent.spec.key, list(agent.spec.categories)

    async def research(self, case: str, budget: int) -> dict:
        t = time.perf_counter()
        res: Research = await self.agent.research(case, budget)
        return res.as_dict() | {"agent": self.key, "seconds": time.perf_counter() - t}

    async def close(self) -> None:
        pass


ROUTER_PROMPT = """You route a bank customer's case to specialist agents. Each finds the bank's policy documents in its
product areas. Choose every specialist whose areas the case touches (most cases need 1-3). Reply with one JSON object:
{{"agents": ["<key>", ...]}}

Specialists:
{cards}

Customer case:
{case}"""


@dataclass
class Orchestrator:
    agents: list  # A2AAgent or LocalAgent
    tools: Tools  # for routing search and backfill (MCP in deployment)
    router: str = "rules"
    llm: object = None
    budget: int = 16_000
    max_agents: int = 3
    min_share: float = 0.2
    backfill: bool = True
    log: list = field(default_factory=list)

    def __post_init__(self) -> None:
        self.by_key = {a.key: a for a in self.agents}

    async def route(self, case: str) -> list[str]:
        if len(self.agents) == 1:
            return [self.agents[0].key]
        hits = await self.tools.search(case, 20)
        share = Counter(OWNER[h["category"]] for h in hits if OWNER.get(h["category"]) in self.by_key)
        total = sum(share.values()) or 1
        rules = [k for k, n in share.most_common() if n / total >= self.min_share][: self.max_agents] or [share.most_common(1)[0][0]]
        if self.router == "rules" or self.llm is None:
            return rules
        cards = "\n".join(f"- {a.key}: {SPECIALISTS[a.key].description}" for a in self.agents if a.key in SPECIALISTS)
        out = await self.llm([{"role": "user", "content": ROUTER_PROMPT.format(cards=cards, case=case)}])
        m = re.search(r"\{.*\}", out, re.S)
        try:
            chosen = [k for k in json.loads(m.group(0))["agents"] if k in self.by_key] if m else []
        except (json.JSONDecodeError, KeyError, TypeError):
            chosen = []
        return chosen[: self.max_agents] or rules

    async def handle(self, case: str) -> dict:
        async with self.tools.session():
            return await self._handle(case)

    async def _handle(self, case: str) -> dict:
        t0 = time.perf_counter()
        keys = await self.route(case)
        t_route = time.perf_counter() - t0
        share = self.budget // len(keys)
        results = await asyncio.gather(*(self.by_key[k].research(case, share) for k in keys))
        t_agents = time.perf_counter() - t0 - t_route
        docs, seen, tokens = [], set(), 0
        lists = [r["documents"] for r in results]
        for i in range(max(map(len, lists), default=0)):
            for lst in lists:
                if i < len(lst) and lst[i]["id"] not in seen and tokens + lst[i]["tokens"] <= self.budget:
                    seen.add(lst[i]["id"])
                    docs.append(lst[i] | {"source": "agent"})
                    tokens += lst[i]["tokens"]
        filled = 0
        if self.backfill and tokens < self.budget:
            extra = []
            for h in await self.tools.search(case, 100):
                if h["id"] not in seen and tokens + h["tokens"] <= self.budget:
                    seen.add(h["id"])
                    extra.append(h)
                    tokens += h["tokens"]
            for i in range(0, len(extra), 8):
                await self.tools.read([h["id"] for h in extra[i:i + 8]])
            docs += [h | {"source": "backfill"} for h in extra]
            filled = len(extra)
        return {"agents": keys, "documents": docs, "tokens": tokens, "backfilled": filled,
                "seconds": {"route": t_route, "agents_parallel": t_agents, "total": time.perf_counter() - t0,
                            "agents_sum": sum(r.get("seconds", 0.0) for r in results)},
                "per_agent": {r.get("agent", k): {"documents": len(r["documents"]), "seconds": r.get("seconds")}
                              for k, r in zip(keys, results, strict=True)}}


async def _main(a) -> None:
    from agentlab.serve.agent import MCPTools, openai_chat

    agents = [await A2AAgent.discover(u) for u in a.agents]
    llm = openai_chat(a.llm_url, a.llm_model) if a.router == "llm" else None
    orch = Orchestrator(agents, MCPTools(a.mcp_url), a.router, llm, a.budget)
    print("discovered:", ", ".join(f"{x.key} ({', '.join(x.categories)})" for x in agents))
    out = await orch.handle(a.case)
    print(json.dumps({k: v for k, v in out.items() if k != "documents"}, indent=1))
    for d in out["documents"]:
        print(f"  [{d['source']}] {d['id']}: {d['title']}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--agents", nargs="+", required=True)
    p.add_argument("--mcp-url", default="http://127.0.0.1:8001/mcp")
    p.add_argument("--router", choices=["rules", "llm"], default="rules")
    p.add_argument("--llm-url", default="http://127.0.0.1:8000")
    p.add_argument("--llm-model", default="Qwen/Qwen3-4B-Instruct-2507")
    p.add_argument("--budget", type=int, default=16_000)
    p.add_argument("--case", required=True)
    asyncio.run(_main(p.parse_args()))


if __name__ == "__main__":
    main()
