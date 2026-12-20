"""python -m agentlab run configs/<experiment>.yaml | report"""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import Experiment
from .report import write_report
from .runner import run


def main() -> None:
    ap = argparse.ArgumentParser(prog="agentlab")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run one experiment config")
    r.add_argument("config", type=Path, nargs="+")
    r.add_argument("--runs-dir", type=Path, default=Path("runs"))
    r.add_argument("--dry-run", action="store_true", help="print the tau2 command only")
    p = sub.add_parser("report", help="compare all runs")
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--out", type=Path, default=Path("results"))
    a = ap.parse_args()
    if a.cmd == "run":
        for cfg in a.config:
            run(Experiment.from_yaml(cfg), a.runs_dir, dry_run=a.dry_run)
    else:
        print(write_report(a.runs_dir, a.out))


if __name__ == "__main__":
    main()
