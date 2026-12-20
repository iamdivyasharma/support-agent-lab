import json
from pathlib import Path

import pytest

from agentlab.config import Endpoint, Experiment, Serving
from agentlab.gpu import parse_smi
from agentlab.gpu import summarise as gpu_summary
from agentlab.metrics import load_results, pass_hat_k, simulation_rows, summarise
from agentlab.report import collect, table
from agentlab.runner import tau2_command

FIXTURE = Path(__file__).parent / "fixtures" / "mock_results.json"


def _sim(task, trial, reward, turns=2, prompt=100, completion=20, gen=0.5):
    msgs = []
    for _ in range(turns):
        msgs.append({"role": "user", "content": "hi"})
        msgs.append({"role": "assistant", "content": "ok", "tool_calls": [{"name": "x"}],
                     "usage": {"prompt_tokens": prompt, "completion_tokens": completion},
                     "generation_time_seconds": gen})
    return {"task_id": task, "trial": trial, "reward_info": {"reward": reward}, "termination_reason": "user_stop",
            "duration": 10.0, "messages": msgs, "agent_cost": None}


def test_real_tau2_output_parses():
    m = summarise(load_results(FIXTURE))
    assert m["n_simulations"] == 4 and m["n_tasks"] == 2 and m["trials_per_task"] == 2
    assert m["pass^1"] == 0.0 and "pass^2" in m


def test_pass_hat_k_matches_definition():
    assert pass_hat_k(4, 2, 1) == 0.5
    assert pass_hat_k(4, 2, 2) == pytest.approx(1 / 6)  # C(2,2)/C(4,2)
    with pytest.raises(ValueError):
        pass_hat_k(1, 1, 2)


def test_summary_accuracy_tokens_speed_and_cost():
    results = {"simulations": [_sim("a", 0, 1.0), _sim("a", 1, 1.0), _sim("b", 0, 0.0), _sim("b", 1, 1.0)]}
    m = summarise(results, wall_seconds=3600, gpu_price_per_hour=0.8)
    assert m["pass^1"] == 0.75  # task a: 2/2, task b: 1/2
    assert m["pass^2"] == 0.5  # task a always succeeds, task b never twice
    assert m["mean_completion_tokens"] == 40 and m["mean_tool_calls"] == 2
    assert m["agent_decode_tok_per_s"] == 40.0  # 160 tokens over 4 s of generation
    assert m["gpu_cost_per_conversation_usd"] == 0.2  # $0.80 for the hour, 4 conversations


def test_partial_reward_is_not_success():
    rows = simulation_rows({"simulations": [_sim("a", 0, 0.5)]})
    assert rows[0]["success"] is False


def test_command_for_banking_with_bm25_and_local_server(tmp_path):
    exp = Experiment(name="x", agent=Endpoint("hosted_vllm/m", api_base="http://localhost:8000/v1"),
                     user=Endpoint("hosted_vllm/u", api_base="http://localhost:8001/v1", temperature=0.7),
                     num_tasks=40)
    cmd = tau2_command(exp, tmp_path)
    assert cmd[:4] == ["tau2", "run", "--domain", "banking_knowledge"]
    assert cmd[cmd.index("--retrieval-config") + 1] == "bm25"
    assert json.loads(cmd[cmd.index("--agent-llm-args") + 1])["api_base"] == "http://localhost:8000/v1"
    assert json.loads(cmd[cmd.index("--user-llm-args") + 1])["temperature"] == 0.7
    assert cmd[cmd.index("--num-tasks") + 1] == "40"


def test_command_with_task_ids_has_no_retrieval_for_other_domains(tmp_path):
    exp = Experiment(name="x", agent=Endpoint("a"), user=Endpoint("u"), domain="telecom", task_ids=["t1", "t2"])
    cmd = tau2_command(exp, tmp_path)
    assert "--retrieval-config" not in cmd
    assert cmd[cmd.index("--task-ids") + 1: cmd.index("--task-ids") + 3] == ["t1", "t2"]


def test_configs_in_repo_load():
    for cfg in Path("configs").glob("*.yaml"):
        exp = Experiment.from_yaml(cfg)
        assert exp.name and exp.agent.model and isinstance(exp.serving, Serving)


def test_nvidia_smi_parsing_and_peaks():
    text = "0, 5120, 15360, 80, 60.5\n1, 9000, 15360, 95, [N/A]\n0, 6144, 15360, 70, 61.5\n"
    rows = [{"t": i, **r} for i, r in enumerate(parse_smi(text))]
    s = gpu_summary(rows)
    assert s["gpu0"]["peak_mem_gib"] == 6.0 and s["gpu0"]["mean_util_pct"] == 75.0
    assert s["gpu1"]["mean_power_w"] is None


def test_report_table(tmp_path):
    run = tmp_path / "r1"
    run.mkdir()
    exp = Experiment(name="x", agent=Endpoint("hosted_vllm/Qwen/Q"), user=Endpoint("u"),
                     serving=Serving(engine="vllm", precision="fp8", gpu="l4", gpu_price_per_hour=0.4))
    meta = {"experiment": exp.to_dict(), "gpu": {"gpu0": {"peak_mem_gib": 12.0}},
            "metrics": {"n_simulations": 40, "pass^1": 0.55, "agent_decode_tok_per_s": 61.0,
                        "mean_duration_s": 80.0, "gpu_cost_per_conversation_usd": 0.002}}
    (run / "run.json").write_text(json.dumps(meta))
    md = table(collect(tmp_path))
    assert "| Qwen/Q | vllm | fp8 | l4 | banking_knowledge | 40 | 0.55 | 61.0 | 80.0 | 12.0 | 0.002 |" in md
