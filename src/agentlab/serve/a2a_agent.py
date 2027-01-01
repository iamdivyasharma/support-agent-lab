"""A specialist research agent served over A2A (Agent2Agent protocol 1.0, official a2a-sdk), using MCP for its tools.

The agent card advertises one skill, `find_policies`, tagged with the agent's product areas, so an orchestrator can
discover which agent covers what. Input: a data part {"case": "...", "budget": 16000} (or plain text). Output: a data
artifact with the documents read, tokens used and the steps taken.

    python -m agentlab.serve.a2a_agent --specialist cards --port 9101 --mcp-url http://127.0.0.1:8001/mcp
    python -m agentlab.serve.a2a_agent --specialist cards --policy llm --llm-url http://127.0.0.1:8000 \
        --llm-model Qwen/Qwen3-4B-Instruct-2507 --port 9101 --mcp-url http://127.0.0.1:8001/mcp
"""

from __future__ import annotations

import argparse
import time

from a2a.helpers import (
    get_data_parts,
    get_message_text,
    new_data_part,
    new_task_from_user_message,
    new_text_message,
    new_text_part,
)
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill, TaskState
from starlette.applications import Starlette

from agentlab.serve.agent import ResearchAgent, ToolCallError
from agentlab.serve.specialists import GENERALIST, SPECIALISTS, Specialist

SKILL = "find_policies"


def agent_card(spec: Specialist, url: str) -> AgentCard:
    return AgentCard(
        name=spec.name, description=spec.description, version="1.0",
        default_input_modes=["application/json", "text/plain"], default_output_modes=["application/json"],
        capabilities=AgentCapabilities(streaming=False),
        supported_interfaces=[AgentInterface(protocol_binding="JSONRPC", url=url, protocol_version="1.0")],
        skills=[AgentSkill(id=SKILL, name=f"Find {spec.key.replace('_', ' ')} policies", description=spec.description,
                           tags=[spec.key, *spec.categories, *spec.tags], examples=list(spec.examples),
                           input_modes=["application/json", "text/plain"], output_modes=["application/json"])],
    )


class ResearchExecutor(AgentExecutor):
    def __init__(self, agent: ResearchAgent) -> None:
        self.agent = agent

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        task = context.current_task or new_task_from_user_message(context.message)
        if not context.current_task:
            await event_queue.enqueue_event(task)
        up = TaskUpdater(event_queue=event_queue, task_id=task.id, context_id=task.context_id)
        data = next(iter(get_data_parts(context.message.parts)), None) or {}
        case = str(data.get("case") or get_message_text(context.message) or "").strip()
        budget = int(data.get("budget", 16_000))
        if not case:
            await up.update_status(state=TaskState.TASK_STATE_FAILED, message=new_text_message("empty case: send the customer's situation"))
            return
        t = time.perf_counter()
        try:
            res = await self.agent.research(case, budget)
        except ToolCallError as e:
            await up.update_status(state=TaskState.TASK_STATE_FAILED, message=new_text_message(f"tool error: {e}"))
            return
        out = res.as_dict() | {"agent": self.agent.spec.key, "seconds": time.perf_counter() - t}
        await up.add_artifact(parts=[new_data_part(out), new_text_part(text=f"{len(res.documents)} policies, {res.tokens} tokens")],
                              name="policies")
        await up.update_status(state=TaskState.TASK_STATE_COMPLETED)

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        raise NotImplementedError("cancel is not supported")


def build_app(agent: ResearchAgent, url: str) -> Starlette:
    card = agent_card(agent.spec, url)
    handler = DefaultRequestHandler(agent_executor=ResearchExecutor(agent), task_store=InMemoryTaskStore(), agent_card=card)
    return Starlette(routes=[*create_agent_card_routes(card), *create_jsonrpc_routes(handler, "/")])


def main() -> None:
    import uvicorn

    from agentlab.serve.agent import MCPTools, openai_chat

    p = argparse.ArgumentParser()
    p.add_argument("--specialist", choices=[*SPECIALISTS, "generalist"], required=True)
    p.add_argument("--mcp-url", default="http://127.0.0.1:8001/mcp")
    p.add_argument("--policy", choices=["rules", "llm"], default="rules")
    p.add_argument("--llm-url", default="http://127.0.0.1:8000")
    p.add_argument("--llm-model", default="Qwen/Qwen3-4B-Instruct-2507")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=9101)
    a = p.parse_args()
    spec = GENERALIST if a.specialist == "generalist" else SPECIALISTS[a.specialist]
    llm = openai_chat(a.llm_url, a.llm_model) if a.policy == "llm" else None
    agent = ResearchAgent(spec, MCPTools(a.mcp_url), a.policy, llm)
    uvicorn.run(build_app(agent, f"http://{a.host}:{a.port}"), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
