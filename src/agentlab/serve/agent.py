"""A policy-research agent for one product area, working through a toolset (direct calls or MCP).

Policies:
- rules: no LLM. Search the case within the agent's areas, add the overviews of the most-hit product area, read in
  that order until the budget is spent. This is the "catalog + backfill" strategy of the offline study, scoped.
- llm: the offline LLM search loop (same prompt, actions and push-back on an early "done"), scoped to the agent's
  areas and followed by a backfill from the agent's own search. Needs an OpenAI-compatible chat endpoint (vLLM, Ollama).

Reading goes through read_documents, so the documents an agent reports are documents it actually fetched.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Protocol

from agentlab.rag.search_loop import SYSTEM, parse_action
from agentlab.serve.kb import MAX_READ, KBError, KnowledgeBase
from agentlab.serve.specialists import Specialist


class Tools(Protocol):
    def session(self): ...  # async context manager around one unit of work
    async def search(self, query: str, k: int = 10, categories: list[str] | None = None) -> list[dict]: ...
    async def list_products(self, category: str) -> list[dict]: ...
    async def read(self, ids: list[str]) -> list[dict]: ...


class ToolCallError(RuntimeError):
    """A tool answered with an error; the message is the tool's own."""


class DirectTools:
    """The knowledge base called in-process (the reference for the MCP parity check)."""

    def __init__(self, kb: KnowledgeBase) -> None:
        self.kb = kb

    @asynccontextmanager
    async def session(self):
        yield

    @staticmethod
    def _call(fn, *args):
        try:
            return fn(*args)
        except KBError as e:  # same behaviour as an MCP tool error, so both paths drive the agent identically
            raise ToolCallError(f"Error executing tool: {e}") from e

    async def search(self, query, k=10, categories=None):
        return self._call(self.kb.search, query, k, list(categories) if categories else None)

    async def list_products(self, category):
        return self._call(self.kb.list_products, category)

    async def read(self, ids):
        return self._call(self.kb.read, list(ids))


class MCPTools:
    """The same three tools, called on an MCP server (URL for Streamable HTTP, or an in-process server in tests).

    The MCP client's connection is tied to the async task that opened it, so each unit of work (one agent's research,
    one orchestrator request) opens its own session and closes it in the same task; concurrent work never shares one.
    """

    def __init__(self, server) -> None:
        import contextvars

        self.server = server
        self._current = contextvars.ContextVar(f"mcp_client_{id(self)}", default=None)
        self.calls: list[tuple[str, float]] = []  # (tool, seconds) for latency reports

    @asynccontextmanager
    async def session(self):
        if self._current.get() is not None:
            yield
            return
        from mcp import Client

        async with Client(self.server) as client:
            token = self._current.set(client)
            try:
                yield
            finally:
                self._current.reset(token)

    async def _call(self, tool: str, args: dict, key: str) -> list[dict]:
        client = self._current.get()
        if client is None:
            async with self.session():
                return await self._call(tool, args, key)
        t = time.perf_counter()
        r = await client.call_tool(tool, args)
        self.calls.append((tool, time.perf_counter() - t))
        if r.is_error:
            raise ToolCallError(r.content[0].text if r.content else f"{tool} failed")
        return r.structured_content[key]

    async def search(self, query, k=10, categories=None):
        args = {"query": query, "k": k} | ({"categories": list(categories)} if categories else {})
        return await self._call("search_policies", args, "results")

    async def list_products(self, category):
        return await self._call("list_products", {"category": category}, "results")

    async def read(self, ids):
        return await self._call("read_documents", {"ids": list(ids)}, "documents")


@dataclass
class Research:
    documents: list[dict] = field(default_factory=list)  # {id, title, category, tokens}, in reading order
    tokens: int = 0
    steps: list[dict] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"documents": self.documents, "tokens": self.tokens, "steps": self.steps}


class ResearchAgent:
    def __init__(self, spec: Specialist, tools: Tools, policy: str = "rules", llm=None, max_steps: int = 16) -> None:
        if policy == "llm" and llm is None:
            raise ValueError("policy 'llm' needs an llm(messages) -> str coroutine")
        self.spec, self.tools, self.policy, self.llm, self.max_steps = spec, tools, policy, llm, max_steps

    async def _read_in_order(self, res: Research, order: list[dict], budget: int) -> None:
        seen = {d["id"] for d in res.documents}
        batch: list[dict] = []
        for h in order:
            if h["id"] in seen or res.tokens + h["tokens"] > budget:
                continue
            seen.add(h["id"])
            batch.append(h)
            res.tokens += h["tokens"]
            if len(batch) == MAX_READ:
                res.documents += await self._fetch(batch)
                batch = []
        if batch:
            res.documents += await self._fetch(batch)

    async def _fetch(self, hits: list[dict]) -> list[dict]:
        got = await self.tools.read([h["id"] for h in hits])
        return [{k: d[k] for k in ("id", "title", "category", "tokens")} for d in got]

    async def research(self, case: str, budget: int = 16_000) -> Research:
        async with self.tools.session():
            return await self._research(case, budget)

    async def _research(self, case: str, budget: int) -> Research:
        res = Research()
        if self.policy == "llm":
            await self._llm_loop(case, budget, res)
        ranked = await self.tools.search(case, 100, list(self.spec.categories))
        order = list(ranked)
        if self.policy == "rules":
            top = Counter(h["category"] for h in ranked[:5]).most_common(1)
            if top:
                overviews = await self.tools.list_products(top[0][0])
                order = _interleave(ranked, overviews)
            res.steps.append({"action": "rules", "category": top[0][0] if top else None})
        await self._read_in_order(res, order, budget)  # rules: the whole plan; llm: backfill after the loop
        return res

    async def _llm_loop(self, case: str, budget: int, res: Research) -> None:
        cats = list(self.spec.categories)
        sys = SYSTEM.format(cats=", ".join(cats), budget=f"{budget:,}", ndocs=budget // 300)
        sys += f"\nYou cover only these product areas: {', '.join(cats)}. Search results are limited to them."
        msgs = [{"role": "system", "content": sys}, {"role": "user", "content": f"Customer situation:\n{case}\n\nFirst action?"}]
        pushed = False
        for _ in range(self.max_steps):
            out = await self.llm(msgs)
            act = parse_action(out)
            res.steps.append(act)
            kind = act.get("action")
            try:
                if kind == "search":
                    hits = await self.tools.search(str(act.get("query", "")), 10, cats)
                    reply = f"Results for '{act.get('query', '')}':\n" + _listing(hits)
                elif kind == "list_products":
                    reply = f"Products in {act.get('category')}:\n" + _listing(await self.tools.list_products(str(act.get("category", ""))))
                elif kind == "read":
                    ids = [i for i in act.get("ids", [])[:MAX_READ] if i not in {d["id"] for d in res.documents}]
                    hits = [{"id": i, "tokens": 0} for i in ids]
                    before = len(res.documents)
                    if ids:
                        docs = await self.tools.read(ids)
                        for d in docs:
                            if res.tokens + d["tokens"] <= budget:
                                res.documents.append({k: d[k] for k in ("id", "title", "category", "tokens")})
                                res.tokens += d["tokens"]
                    added = res.documents[before:]
                    reply = (f"Read {len(added)} documents ({res.tokens} tokens used, {budget - res.tokens} left): "
                             + ", ".join(d["title"] for d in added)) if hits else "Nothing new to read."
                elif kind == "done":
                    if res.tokens < budget // 2 and not pushed:
                        pushed = True
                        reply = (f"You have read {len(res.documents)} documents ({res.tokens} of {budget} tokens). Most "
                                 "cases need 10-20 policies. Search for any need not yet covered and read them, or reply "
                                 "done again to finish.")
                    else:
                        return
                else:
                    reply = "Invalid action: reply with one JSON object as described."
            except ToolCallError as e:  # the tool's own message, so the model can correct the call
                reply = f"Tool error: {e}"
            msgs += [{"role": "assistant", "content": out.strip()[:600]}, {"role": "user", "content": reply + "\n\nNext action?"}]


def _listing(hits: list[dict]) -> str:
    return "\n".join(f"- {h['id']}: {h['title']}" for h in hits) or "(no results)"


def _interleave(*lists: list[dict]) -> list[dict]:
    out, seen = [], set()
    for i in range(max(map(len, lists), default=0)):
        for lst in lists:
            if i < len(lst) and lst[i]["id"] not in seen:
                seen.add(lst[i]["id"])
                out.append(lst[i])
    return out


def openai_chat(base_url: str, model: str, max_tokens: int = 160, timeout: float = 120.0):
    """llm(messages) -> str against an OpenAI-compatible /v1/chat/completions endpoint, greedy."""
    import asyncio

    import httpx

    clients: dict[int, httpx.AsyncClient] = {}  # an async HTTP client belongs to one event loop; agents may run in several

    async def llm(messages: list[dict]) -> str:
        loop = id(asyncio.get_running_loop())
        if loop not in clients:
            clients[loop] = httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=timeout)
        r = await clients[loop].post("/v1/chat/completions", json={"model": model, "messages": messages, "temperature": 0,
                                                             "max_tokens": max_tokens})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"] or ""

    return llm


def dumps(res: Research) -> str:
    return json.dumps(res.as_dict())
