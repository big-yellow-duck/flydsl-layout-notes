"""Run a small group of graph challenges in separate processes under one lock.

Run only through batch.sh. The enclosing run.sh retains the device lock while
each child exits, in order. One lock turn covers one direction of one phase.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
F = LAB / "runs/dec31_pairs"


def launch(args, name, seed):
    rank = args.index
    screen = args.stage == "screen"
    rotate = args.stage == "rotate"
    ordinal = rank + (2 if rotate else 0)
    suffix = ".valid" if screen else (".rotation" if rotate else "")
    plan = F / (name + suffix + ".json")
    if not json.loads(plan.read_text()):
        assert rotate
        return
    path = F / f"{name}.{args.stage}{rank}.jsonl"
    if screen:
        assert rank == 0
        path = F / f"{name}0.jsonl"
    cmd = [
        sys.executable,
        "-u",
        str(LAB / "paired_study/trials.py"),
        str(path),
        "--plan",
        str(plan),
        "--routes",
        str(args.routes),
        "--seed",
        str(seed + ordinal * 130061),
        "--rounds",
        "12" if screen else "24",
    ]
    if rank:
        cmd.append("--reverse")
    if rotate:
        cmd.extend(["--rank", str(rank)])
    if screen:
        cmd.extend(["--second", str(F / f"{name}1.jsonl")])
    print("Starting", *cmd, flush=True)
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    assert os.environ["KV_DTYPE"] == "bfloat16"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("confirm", "rotate", "screen"))
    p.add_argument("index", type=int, choices=(0, 1))
    p.add_argument("routes", type=Path)
    p.add_argument("jobs", nargs="+")
    args = p.parse_args()
    jobs = [job.split(":") for job in args.jobs]
    assert 1 <= len(jobs) <= 3 and len({name for name, _ in jobs}) == len(jobs)
    for name, seed in reversed(jobs) if args.index else jobs:
        launch(args, name, int(seed))
