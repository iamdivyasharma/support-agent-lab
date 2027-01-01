"""The banking policy knowledge base as an MCP server (Model Context Protocol, official Python SDK 2.x).

Any MCP client (Claude Desktop, an IDE, the A2A agent in this package) gets three tools and two resources:
    search_policies(query, k, categories)   ranked policy documents (id, title, product area, token cost)
    list_products(category)      each product's overview document in a category
    read_documents(ids)          full text of up to 8 documents
    kb://categories, kb://stats

    python -m agentlab.serve.mcp_server --tau2-data /path/to/tau2-bench/data --transport http --port 8001
    python -m agentlab.serve.mcp_server --tau2-data ... --transport stdio      # for Claude Desktop and other local clients
"""

from __future__ import annotations

import argparse

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, Field

from agentlab.serve.kb import MAX_K, MAX_READ, KBError, KnowledgeBase


class PolicyHit(BaseModel):
    id: str = Field(description="document id, pass it to read_documents")
    title: str
    category: str = Field(description="product area the document belongs to")
    tokens: int = Field(description="approximate tokens the document costs to read")


class PolicyHits(BaseModel):
    results: list[PolicyHit]


class PolicyDoc(PolicyHit):
    content: str


class PolicyDocs(BaseModel):
    documents: list[PolicyDoc]


INSTRUCTIONS = ("Bank policy knowledge base (698 documents: products, fees, eligibility, disputes, transfers, account "
                "rules). Search for each separate need, use list_products when a customer compares products, then read "
                "the documents you need. Reading costs context tokens; each result shows its cost.")


def build_server(kb: KnowledgeBase, name: str = "banking-policies") -> MCPServer:
    srv = MCPServer(name, instructions=INSTRUCTIONS, version="1.0")

    def call(fn, *args):
        try:
            return fn(*args)
        except KBError as e:  # a message the model can act on, not a generic failure
            raise ToolError(str(e)) from e

    @srv.tool(structured_output=True)
    def search_policies(query: str, k: int = 10, categories: list[str] | None = None) -> PolicyHits:
        """Search the bank's policy documents. Use a specific query: product name plus fee, eligibility, limit or
        procedure. Returns up to k documents (1-100), best first; `categories` limits the search to those product
        areas (names in kb://categories)."""
        return PolicyHits(results=[PolicyHit(**h) for h in call(kb.search, query, k, categories)])

    @srv.tool(structured_output=True)
    def list_products(category: str) -> PolicyHits:
        """List the overview document of every product in a category (see resource kb://categories for valid names).
        Use it when a customer is choosing between products."""
        return PolicyHits(results=[PolicyHit(**h) for h in call(kb.list_products, category)])

    @srv.tool(structured_output=True)
    def read_documents(ids: list[str]) -> PolicyDocs:
        """Return the full text of up to 8 policy documents, by the ids that search_policies or list_products gave."""
        return PolicyDocs(documents=[PolicyDoc(**d) for d in call(kb.read, ids)])

    @srv.resource("kb://categories", name="categories", mime_type="text/plain")
    def categories() -> str:
        return "\n".join(kb.categories())

    @srv.resource("kb://stats", name="stats", mime_type="application/json")
    def stats() -> dict:
        return kb.stats() | {"max_k": MAX_K, "max_read": MAX_READ}

    return srv


def load_kb(tau2_data: str, retriever: str = "bm25", embedder: str = "Qwen/Qwen3-Embedding-0.6B") -> KnowledgeBase:
    from agentlab.rag.data import load_docs
    from agentlab.rag.retrievers import BM25, Dense

    docs = load_docs(tau2_data)
    return KnowledgeBase.build(docs, Dense(docs, embedder) if retriever == "dense" else BM25(docs))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tau2-data", required=True)
    p.add_argument("--retriever", choices=["bm25", "dense"], default="bm25")
    p.add_argument("--embedder", default="Qwen/Qwen3-Embedding-0.6B")
    p.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8001)
    a = p.parse_args()
    srv = build_server(load_kb(a.tau2_data, a.retriever, a.embedder))
    if a.transport == "stdio":
        srv.run("stdio")
    else:
        import uvicorn

        uvicorn.run(srv.streamable_http_app(stateless_http=True, json_response=True, host=a.host), host=a.host,
                    port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
