"""The banking knowledge base as a stateless service: search, list products, read documents.

One object serves every transport (direct calls, MCP, the agent), so a difference in results between them can only
come from the transport. Bad input raises KBError with a message an LLM can act on; it never falls back to a plausible
default (a tool that answers bad input with defaults is a grounding bug: the model cites what it was given).
"""

from __future__ import annotations

from dataclasses import dataclass

from agentlab.rag.data import Doc
from agentlab.rag.strategies import CATEGORIES, Catalog, parse_id

MAX_K = 100
MAX_READ = 8


class KBError(ValueError):
    """Bad tool input; the message says how to fix the call."""


def doc_tokens(doc: Doc) -> int:
    return max(1, len(doc.text) // 4)  # same estimate the offline search loop used


@dataclass
class KnowledgeBase:
    docs: list[Doc]
    retriever: object  # anything with rank(queries, k) -> list[list[str]]
    catalog: Catalog

    def __post_init__(self) -> None:
        self.by_id = {d.id: d for d in self.docs}

    @classmethod
    def build(cls, docs: list[Doc], retriever) -> KnowledgeBase:
        return cls(docs, retriever, Catalog(docs))

    def _hit(self, doc_id: str) -> dict:
        d = self.by_id[doc_id]
        return {"id": d.id, "title": d.title, "category": parse_id(d.id)[0], "tokens": doc_tokens(d)}

    def search(self, query: str, k: int = 10, categories: list[str] | None = None) -> list[dict]:
        """Top k documents; with `categories`, only documents in those product areas (ranked over the whole base)."""
        if not query or not query.strip():
            raise KBError("query is empty: describe what the customer needs, e.g. 'gold card annual fee'")
        if not 1 <= k <= MAX_K:
            raise KBError(f"k must be between 1 and {MAX_K}, got {k}")
        if categories:
            bad = [c for c in categories if c not in CATEGORIES]  # a known area with no documents is valid, just empty
            if bad:
                raise KBError(f"unknown categories: {', '.join(bad)}; valid: {', '.join(CATEGORIES)}")
            ids = [i for i in self.retriever.rank([query], len(self.docs))[0] if parse_id(i)[0] in categories][:k]
        else:
            ids = self.retriever.rank([query], k)[0]
        return [self._hit(i) for i in ids]

    def search_many(self, queries: list[str], k: int = 10) -> list[list[dict]]:
        for q in queries:
            if not q or not q.strip():
                raise KBError("one of the queries is empty")
        return [[self._hit(i) for i in ids] for ids in self.retriever.rank(queries, k)]

    def categories(self) -> list[str]:
        return [c for c in CATEGORIES if c in self.catalog.products]

    def list_products(self, category: str) -> list[dict]:
        if category not in CATEGORIES:
            raise KBError(f"unknown category '{category}'; valid categories: {', '.join(self.categories())}")
        return [self._hit(i) for i in self.catalog.overviews(category)]

    def read(self, ids: list[str]) -> list[dict]:
        if not ids:
            raise KBError("ids is empty: pass document ids returned by search or list_products")
        if len(ids) > MAX_READ:
            raise KBError(f"read at most {MAX_READ} documents per call, got {len(ids)}")
        unknown = [i for i in ids if i not in self.by_id]
        if unknown:
            raise KBError(f"unknown document ids: {', '.join(unknown[:5])}; use ids exactly as search returned them")
        return [self._hit(i) | {"content": self.by_id[i].content} for i in ids]

    def stats(self) -> dict:
        return {"documents": len(self.docs), "categories": len(self.categories()),
                "retriever": getattr(self.retriever, "name", type(self.retriever).__name__)}
