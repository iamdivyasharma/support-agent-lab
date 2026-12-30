"""LLM-driven search loop: the agent decides what to look up next from what it has already read.

Offline and cheap: no simulated customer, no account tools, one GPU. Each task runs this loop:

    situation -> [LLM picks an action] -> tool result -> [LLM picks an action] -> ... -> done

Actions (one JSON object per step):
    {"action": "search", "query": "..."}             -> top results as (id, title)
    {"action": "list_products", "category": "..."}   -> each product's overview document in the category
    {"action": "read", "ids": ["doc_...", ...]}      -> documents added to the agent's context (costs tokens)
    {"action": "done"}

Scored on the documents the agent actually read, against the benchmark's required documents, under the
same token budget as the static strategies. All tasks advance one step at a time in a single batch.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from agentlab.rag.data import Doc
from agentlab.rag.strategies import CATEGORIES, Catalog

SYSTEM = """You are a bank support agent preparing to help a customer. Before answering, gather every bank policy
document you will need from the knowledge base. Tools (reply with exactly one JSON object per turn):
- {{"action": "search", "query": "<specific search, e.g. product name + fee/eligibility/limit>"}}
- {{"action": "list_products", "category": "<one of: {cats}>"}}
- {{"action": "read", "ids": ["<doc id>", ...]}}   (reading costs context; read what you need)
- {{"action": "done"}}   (when you have every policy needed to answer)
Search for each separate thing the customer needs (each product they are comparing, its fees, eligibility rules,
procedures). Use list_products when the customer is choosing between products.
Budget: you may read up to {budget} tokens of documents (about {ndocs} documents). Unused budget is wasted. Cases
usually need 10-20 policy documents: the product pages AND the general policies on fees, eligibility, disputes,
transfers, account rules and procedures that apply. Read several documents per read action. Only reply done
when every need is covered or the budget is nearly used."""  # METHOD v2


@dataclass
class Episode:
    task_id: str
    situation: str
    read: list[str] = field(default_factory=list)
    tokens: int = 0
    steps: list[dict] = field(default_factory=list)
    done: bool = False


def parse_action(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {"action": "invalid", "raw": text[:200]}
    try:
        a = json.loads(m.group(0))
        return a if isinstance(a, dict) and "action" in a else {"action": "invalid", "raw": text[:200]}
    except json.JSONDecodeError:
        return {"action": "invalid", "raw": text[:200]}


class SearchEnv:
    def __init__(self, docs: list[Doc], retriever, catalog: Catalog, top: int = 10, budget: int = 16_000) -> None:
        self.docs = {d.id: d for d in docs}
        self.tokens = {d.id: max(1, len(d.text) // 4) for d in docs}
        self.retriever, self.catalog, self.top, self.budget = retriever, catalog, top, budget

    def _listing(self, ids: list[str]) -> str:
        return "\n".join(f"- {i}: {self.docs[i].title}" for i in ids if i in self.docs) or "(no results)"

    def step(self, ep: Episode, action: dict, search_result: list[str] | None = None) -> str:
        kind = action.get("action")
        ep.steps.append(action)
        if kind == "search":
            return f"Results for '{action.get('query', '')}':\n" + self._listing(search_result or [])
        if kind == "list_products":
            cat = str(action.get("category", ""))
            return f"Products in {cat}:\n" + self._listing(self.catalog.overviews(cat)) if cat in self.catalog.products \
                else f"Unknown category '{cat}'. Categories: {', '.join(CATEGORIES)}"
        if kind == "read":
            added = []
            for i in action.get("ids", [])[:8]:
                if i in self.docs and i not in ep.read and ep.tokens + self.tokens[i] <= self.budget:
                    ep.read.append(i)
                    ep.tokens += self.tokens[i]
                    added.append(i)
            left = self.budget - ep.tokens
            return f"Read {len(added)} documents ({ep.tokens} tokens used, {left} left): " + ", ".join(
                self.docs[i].title for i in added)
        if kind == "done":
            if ep.tokens < self.budget // 2 and not getattr(ep, "pushed", False):
                ep.pushed = True
                return (f"You have read {len(ep.read)} documents ({ep.tokens} of {self.budget} tokens). Most cases need "
                        "10-20 policies. Search for any need not yet covered (fees, eligibility, procedures, related "
                        "products) and read them, or reply done again to finish.")
            ep.done = True
            return "done"
        return "Invalid action: reply with one JSON object as described."


def run_loop(env: SearchEnv, situations: dict[str, str], generate, max_steps: int = 8) -> list[Episode]:
    """`generate(list_of_message_lists) -> list[str]` is the LLM, batched over all unfinished tasks."""
    sys = SYSTEM.format(cats=", ".join(CATEGORIES), budget=f"{env.budget:,}", ndocs=env.budget // 300)
    eps = [Episode(t, s) for t, s in situations.items()]
    convs = {e.task_id: [{"role": "system", "content": sys},
                         {"role": "user", "content": f"Customer situation:\n{e.situation}\n\nFirst action?"}] for e in eps}
    for _ in range(max_steps):
        live = [e for e in eps if not e.done]
        if not live:
            break
        outs = generate([convs[e.task_id] for e in live])
        actions = [parse_action(o) for o in outs]
        queries = [a.get("query", "") for a in actions if a.get("action") == "search"]
        ranked = iter(env.retriever.rank(queries, env.top) if queries else [])
        for e, out, a in zip(live, outs, actions, strict=True):
            res = env.step(e, a, next(ranked) if a.get("action") == "search" else None)
            convs[e.task_id] += [{"role": "assistant", "content": out.strip()[:600]},
                                 {"role": "user", "content": res + "\n\nNext action?"}]
    return eps


def hf_generator(model: str, max_new_tokens: int = 160, batch_size: int = 16):
    """Batched greedy generation with Hugging Face transformers (fp16 on a T4)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model, padding_side="left")
    lm = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.float16, device_map="auto")

    def generate(conversations: list[list[dict]]) -> list[str]:
        out, i, bs = [], 0, batch_size
        while i < len(conversations):
            prompts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True)
                       for c in conversations[i:i + bs]]
            enc = tok(prompts, return_tensors="pt", padding=True).to(lm.device)
            try:
                with torch.no_grad():
                    gen = lm.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=tok.pad_token_id or tok.eos_token_id)
            except torch.OutOfMemoryError:
                del enc
                torch.cuda.empty_cache()
                if bs == 1:
                    raise
                bs = max(1, bs // 2)
                print(f"out of memory: batch size -> {bs}", flush=True)
                continue
            out += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            i += len(prompts)
            del enc, gen
        return out  # OOM-SAFE

    return generate
