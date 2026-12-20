"""Run one experiment: call tau2, sample the GPUs meanwhile, save results and metadata together."""

from __future__ import annotations

import json
import shlex
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

from .config import Experiment
from .gpu import GPUSampler
from .metrics import load_results, summarise


def tau2_command(exp: Experiment, save_dir: Path) -> list[str]:
    cmd = ["tau2", "run", "--domain", exp.domain,
           "--agent-llm", exp.agent.model, "--agent-llm-args", json.dumps(exp.agent.llm_args()),
           "--user-llm", exp.user.model, "--user-llm-args", json.dumps(exp.user.llm_args()),
           "--num-trials", str(exp.num_trials), "--max-concurrency", str(exp.max_concurrency),
           "--save-to", str(save_dir)]
    if exp.domain == "banking_knowledge" and exp.retrieval_config:
        cmd += ["--retrieval-config", exp.retrieval_config]
    if exp.task_ids:
        cmd += ["--task-ids", *exp.task_ids]
    elif exp.task_split:
        cmd += ["--task-split-name", exp.task_split]
    if exp.num_tasks:
        cmd += ["--num-tasks", str(exp.num_tasks)]
    return cmd


def find_results(save_dir: Path) -> Path:
    direct = save_dir / "results.json"
    if direct.exists():
        return direct
    found = sorted(save_dir.rglob("results.json"))
    if not found:
        raise FileNotFoundError(f"tau2 wrote no results.json under {save_dir}")
    return found[-1]


def run(exp: Experiment, runs_dir: Path = Path("runs"), dry_run: bool = False) -> dict:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = runs_dir / f"{exp.name}-{stamp}"
    out = out.resolve()  # tau2 resolves relative --save-to paths against its own data folder
    cmd = tau2_command(exp, out / "tau2")
    if dry_run:
        print(shlex.join(cmd))
        return {"command": cmd}
    out.mkdir(parents=True, exist_ok=True)
    with GPUSampler() as sampler:
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, check=False)
        wall = time.perf_counter() - t0
    meta = {"experiment": exp.to_dict(), "command": cmd, "exit_code": proc.returncode,
            "wall_seconds": round(wall, 1), "gpu": sampler.summary(), "finished_utc": stamp}
    if proc.returncode == 0:
        results = load_results(find_results(out / "tau2"))
        meta["metrics"] = summarise(results, wall, exp.serving.gpu_price_per_hour)
    (out / "run.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta.get("metrics", {"exit_code": proc.returncode}), indent=2))
    return meta
