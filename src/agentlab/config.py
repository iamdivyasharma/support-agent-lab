"""Experiment configuration: one YAML file = one measured run."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml


@dataclass
class Endpoint:
    """A model behind an OpenAI-compatible server (vLLM, TensorRT-LLM, Ollama) or a hosted API.

    `model` uses LiteLLM naming, as tau2 does: "hosted_vllm/Qwen/Qwen3.5-9B", "ollama_chat/qwen2.5:3b",
    "openai/gpt-4.1".
    """

    model: str
    api_base: str | None = None
    temperature: float = 0.0
    extra: dict = field(default_factory=dict)

    def llm_args(self) -> dict:
        args = {"temperature": self.temperature, **self.extra}
        if self.api_base:
            args["api_base"] = self.api_base
        return args


@dataclass
class Serving:
    """What the agent model runs on; recorded with the results and used for cost."""

    engine: str = "api"  # vllm | trtllm | ollama | api | mock
    precision: str = "bf16"  # bf16 | fp16 | fp8 | int8 | awq-int4 | gguf-q4 ...
    gpu: str = "none"  # t4 | l4 | rtx4090 | a100-80 | h100 | rtx3050-laptop | none
    gpu_price_per_hour: float = 0.0  # USD, for cost per conversation
    gpus: int = 1


@dataclass
class Experiment:
    name: str
    agent: Endpoint
    user: Endpoint
    domain: str = "banking_knowledge"
    retrieval_config: str | None = "bm25"  # banking_knowledge only; bm25 needs no embedding API
    num_tasks: int | None = None
    task_ids: list[str] | None = None
    task_split: str | None = None
    num_trials: int = 1
    max_concurrency: int = 4
    serving: Serving = field(default_factory=Serving)
    notes: str = ""

    @classmethod
    def from_yaml(cls, path: str | Path) -> Experiment:
        raw = yaml.safe_load(Path(path).read_text())
        raw["agent"] = Endpoint(**raw["agent"])
        raw["user"] = Endpoint(**raw["user"])
        raw["serving"] = Serving(**raw.get("serving", {}))
        return cls(**raw)

    def to_dict(self) -> dict:
        return asdict(self)
