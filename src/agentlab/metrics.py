"""Turn a tau2 results.json into the numbers the model study compares.

Accuracy uses tau2's own definitions: a conversation succeeds when its reward is 1, and
pass^k is the chance that k independent trials of the same task all succeed
(estimated per task as C(successes, k) / C(trials, k), then averaged over tasks).
"""

from __future__ import annotations

import json
from collections import defaultdict
from math import comb
from pathlib import Path

SUCCESS = 1.0 - 1e-6


def pass_hat_k(num_trials: int, successes: int, k: int) -> float:
    if num_trials < k:
        raise ValueError(f"need at least {k} trials, got {num_trials}")
    return comb(successes, k) / comb(num_trials, k)


def load_results(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def _usage(msg: dict, key: str) -> int:
    usage = msg.get("usage") or {}
    return int(usage.get(key) or 0)


def simulation_rows(results: dict) -> list[dict]:
    rows = []
    for sim in results.get("simulations", []):
        msgs = sim.get("messages") or []
        agent = [m for m in msgs if m.get("role") == "assistant"]
        reward = (sim.get("reward_info") or {}).get("reward")
        gen = [m.get("generation_time_seconds") for m in agent if m.get("generation_time_seconds")]
        rows.append({
            "task_id": sim.get("task_id"),
            "trial": sim.get("trial"),
            "reward": reward,
            "success": reward is not None and reward >= SUCCESS,
            "termination": str(sim.get("termination_reason")),
            "duration_s": sim.get("duration"),
            "agent_turns": len(agent),
            "tool_calls": sum(len(m.get("tool_calls") or []) for m in agent),
            "prompt_tokens": sum(_usage(m, "prompt_tokens") for m in agent),
            "completion_tokens": sum(_usage(m, "completion_tokens") for m in agent),
            "agent_gen_s": sum(gen),
            "agent_cost": sim.get("agent_cost"),
        })
    return rows


def summarise(results: dict, wall_seconds: float | None = None, gpu_price_per_hour: float = 0.0) -> dict:
    rows = simulation_rows(results)
    n = len(rows)
    if n == 0:
        return {"n_simulations": 0}
    by_task: dict[str, list[bool]] = defaultdict(list)
    for r in rows:
        by_task[r["task_id"]].append(r["success"])
    max_k = min(len(v) for v in by_task.values())
    pass_k = {k: sum(pass_hat_k(len(v), sum(v), k) for v in by_task.values()) / len(by_task)
              for k in range(1, max_k + 1)}
    comp = sum(r["completion_tokens"] for r in rows)
    gen_s = sum(r["agent_gen_s"] for r in rows)
    infra = sum("infra" in r["termination"].lower() for r in rows)

    def mean(key: str) -> float | None:
        vals = [r[key] for r in rows if r[key] is not None]
        return round(sum(vals) / len(vals), 3) if vals else None

    out = {
        "n_simulations": n,
        "n_tasks": len(by_task),
        "trials_per_task": max_k,
        **{f"pass^{k}": round(v, 4) for k, v in pass_k.items()},
        "infra_errors": infra,
        "mean_duration_s": mean("duration_s"),
        "mean_agent_turns": mean("agent_turns"),
        "mean_tool_calls": mean("tool_calls"),
        "mean_prompt_tokens": mean("prompt_tokens"),
        "mean_completion_tokens": mean("completion_tokens"),
        "agent_decode_tok_per_s": round(comp / gen_s, 1) if gen_s > 0 and comp > 0 else None,
    }
    api_costs = [r["agent_cost"] for r in rows if r["agent_cost"]]
    if api_costs:
        out["api_cost_per_conversation_usd"] = round(sum(api_costs) / n, 5)
    if wall_seconds and gpu_price_per_hour:
        # a dedicated GPU is paid for the whole run, whether or not it is busy
        out["gpu_cost_per_conversation_usd"] = round(wall_seconds / 3600 * gpu_price_per_hour / n, 5)
    return out
