"""Retrievers behind one interface: rank(queries, k) -> list of ranked doc ids per query.

- BM25: keyword match, no model, the baseline every RAG system should beat.
- Dense: sentence embeddings (default Qwen3-Embedding-0.6B), cosine similarity.
- Hybrid: reciprocal rank fusion (RRF) of BM25 and dense; no score calibration needed.
- Reranked: a cross-encoder rescores the top candidates of a first-stage retriever.
"""

from __future__ import annotations

import re
import time

import numpy as np

from agentlab.rag.data import Doc

TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


class BM25:
    name = "bm25"

    def __init__(self, docs: list[Doc]) -> None:
        from rank_bm25 import BM25Okapi

        self.ids = [d.id for d in docs]
        self.index = BM25Okapi([tokenize(d.text) for d in docs])

    def scores(self, query: str) -> np.ndarray:
        return np.asarray(self.index.get_scores(tokenize(query)))

    def rank(self, queries: list[str], k: int) -> list[list[str]]:
        return [[self.ids[i] for i in np.argsort(-self.scores(q))[:k]] for q in queries]


class Dense:
    def __init__(self, docs: list[Doc], model: str = "Qwen/Qwen3-Embedding-0.6B", batch_size: int = 4,
                 encoder=None, query_prompt: str | None = "query", max_seq_length: int = 2048) -> None:
        self.name = "dense:" + model.split("/")[-1]
        self.ids = [d.id for d in docs]
        if encoder is None:
            import torch
            from sentence_transformers import SentenceTransformer

            # fp16 on GPU halves memory; documents average ~300 tokens (max ~2k), so 2048 truncates nothing material
            kw = {"model_kwargs": {"torch_dtype": torch.float16}} if torch.cuda.is_available() else {}
            encoder = SentenceTransformer(model, **kw)
            encoder.max_seq_length = max_seq_length
        self.encoder = encoder
        self.query_prompt = query_prompt
        t0 = time.perf_counter()
        self.doc_emb = self._encode([d.text for d in docs], batch_size, is_query=False)
        self.index_seconds = time.perf_counter() - t0

    def _encode(self, texts: list[str], batch_size: int = 4, is_query: bool = False) -> np.ndarray:
        kw = {"batch_size": batch_size, "normalize_embeddings": True}
        if is_query and self.query_prompt:
            prompts = getattr(self.encoder, "prompts", None) or {}
            if self.query_prompt in prompts:
                kw["prompt_name"] = self.query_prompt
        return np.asarray(self.encoder.encode(texts, **kw))

    def rank(self, queries: list[str], k: int) -> list[list[str]]:
        q = self._encode(queries, is_query=True)
        sims = q @ self.doc_emb.T
        return [[self.ids[i] for i in np.argsort(-row)[:k]] for row in sims]


class Hybrid:
    """Reciprocal rank fusion: score(d) = sum over retrievers of 1 / (c + rank). c = 60 is the usual constant."""

    def __init__(self, retrievers: list, depth: int = 100, c: int = 60) -> None:
        self.retrievers, self.depth, self.c = retrievers, depth, c
        self.name = "hybrid(" + "+".join(r.name.split(":")[0] for r in retrievers) + ")"

    def rank(self, queries: list[str], k: int) -> list[list[str]]:
        runs = [r.rank(queries, self.depth) for r in self.retrievers]
        out = []
        for qi in range(len(queries)):
            score: dict[str, float] = {}
            for run in runs:
                for pos, d in enumerate(run[qi]):
                    score[d] = score.get(d, 0.0) + 1.0 / (self.c + pos + 1)
            out.append(sorted(score, key=score.get, reverse=True)[:k])
        return out


class Reranked:
    def __init__(self, first_stage, docs: list[Doc], model: str = "BAAI/bge-reranker-v2-m3", depth: int = 50,
                 scorer=None, max_length: int = 1024) -> None:
        self.first, self.depth = first_stage, depth
        self.text = {d.id: d.text for d in docs}
        self.name = f"{first_stage.name}+rerank:{model.split('/')[-1]}"
        if scorer is None:
            import torch
            from sentence_transformers import CrossEncoder

            kw = {"model_kwargs": {"torch_dtype": torch.float16}} if torch.cuda.is_available() else {}
            ce = CrossEncoder(model, max_length=max_length, **kw)
            scorer = lambda pairs: ce.predict(pairs, batch_size=8)  # noqa: E731
        self.scorer = scorer

    def rank(self, queries: list[str], k: int) -> list[list[str]]:
        cands = self.first.rank(queries, self.depth)
        out = []
        for q, c in zip(queries, cands, strict=True):
            s = np.asarray(self.scorer([(q, self.text[d]) for d in c]))
            out.append([c[i] for i in np.argsort(-s)[:k]])
        return out
