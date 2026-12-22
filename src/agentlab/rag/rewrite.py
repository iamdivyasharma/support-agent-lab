"""Query rewriting: an LLM turns the customer's situation into a few short search queries, the way an
agent would search a policy knowledge base; their rankings are fused with RRF (multi-query retrieval)."""

from __future__ import annotations

import json
import re

PROMPT = """You are a bank support agent about to search the bank's policy knowledge base.
Customer situation:
{need}

Write {n} short, different search queries (each under 12 words) that would find the policy documents
needed to help this customer: products, fees, eligibility rules and procedures. Return only a JSON list of strings."""


def parse_queries(text: str, n: int) -> list[str]:
    m = re.search(r"\[.*\]", text, re.S)
    if m:
        try:
            qs = [q.strip() for q in json.loads(m.group(0)) if isinstance(q, str) and q.strip()]
            if qs:
                return qs[:n]
        except json.JSONDecodeError:
            pass
    lines = [re.sub(r"^[\s\-\d.)\"]+|\"$", "", ln).strip() for ln in text.splitlines()]
    return [ln for ln in lines if 3 <= len(ln.split()) <= 20][:n]


def rewrite_queries(needs: list[str], model: str = "Qwen/Qwen2.5-3B-Instruct", n: int = 3,
                    generate=None) -> list[list[str]]:
    """Returns n queries per need. `generate` (list[str] -> list[str]) can be injected for tests."""
    if generate is None:
        from transformers import pipeline

        pipe = pipeline("text-generation", model=model, torch_dtype="auto", device_map="auto")

        def generate(prompts):
            msgs = [[{"role": "user", "content": p}] for p in prompts]
            outs = pipe(msgs, max_new_tokens=160, do_sample=False, batch_size=8)
            return [o[0]["generated_text"][-1]["content"] for o in outs]

    raw = generate([PROMPT.format(need=x[:4000], n=n) for x in needs])
    return [parse_queries(r, n) or [x[:300]] for r, x in zip(raw, needs, strict=True)]


def multi_query_rank(retriever, query_sets: list[list[str]], k: int, c: int = 60) -> list[list[str]]:
    flat = [q for qs in query_sets for q in qs]
    runs = retriever.rank(flat, k)
    out, i = [], 0
    for qs in query_sets:
        score: dict[str, float] = {}
        for run in runs[i:i + len(qs)]:
            for pos, d in enumerate(run):
                score[d] = score.get(d, 0.0) + 1.0 / (c + pos + 1)
        i += len(qs)
        out.append(sorted(score, key=score.get, reverse=True)[:k])
    return out
