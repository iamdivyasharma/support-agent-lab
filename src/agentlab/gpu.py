"""Sample GPU memory, utilisation and power with nvidia-smi while a run is in progress."""

from __future__ import annotations

import shutil
import subprocess
import threading
import time

QUERY = "index,memory.used,memory.total,utilization.gpu,power.draw"


def parse_smi(text: str) -> list[dict]:
    rows = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 5:
            continue

        def num(x: str) -> float:
            try:
                return float(x.split()[0])
            except (ValueError, IndexError):
                return float("nan")

        rows.append({"gpu": int(num(parts[0])), "mem_used_mib": num(parts[1]), "mem_total_mib": num(parts[2]),
                     "util_pct": num(parts[3]), "power_w": num(parts[4])})
    return rows


class GPUSampler:
    """Background sampler. A no-op where nvidia-smi does not exist (CPU-only machines, CI)."""

    def __init__(self, interval_s: float = 1.0):
        self.interval_s = interval_s
        self.available = shutil.which("nvidia-smi") is not None
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            proc = subprocess.run(["nvidia-smi", f"--query-gpu={QUERY}", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True, check=False)
            t = time.time()
            for row in parse_smi(proc.stdout):
                self.samples.append({"t": t, **row})
            self._stop.wait(self.interval_s)

    def __enter__(self) -> GPUSampler:
        if self.available:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def summary(self) -> dict:
        return summarise(self.samples)


def summarise(samples: list[dict]) -> dict:
    out: dict = {}
    for gpu in sorted({s["gpu"] for s in samples}):
        rows = [s for s in samples if s["gpu"] == gpu]
        mem = [r["mem_used_mib"] for r in rows]
        util = [r["util_pct"] for r in rows]
        power = [r["power_w"] for r in rows if r["power_w"] == r["power_w"]]
        out[f"gpu{gpu}"] = {
            "peak_mem_gib": round(max(mem) / 1024, 2),
            "mean_util_pct": round(sum(util) / len(util), 1),
            "mean_power_w": round(sum(power) / len(power), 1) if power else None,
            "samples": len(rows),
        }
    return out
