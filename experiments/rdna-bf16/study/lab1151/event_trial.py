"""Run the existing HC or shared-MLP graph trials with per-replay HIP events.

The confirm and rotate stages use the original operands, checks, baselines
and permutation schedules. Source fingerprints retain the original kernel
and plan digests, plus a separate timing fingerprint for this clock.
"""

import argparse
import hashlib
import json
from pathlib import Path
import runpy
import sys

import torch
from vllm.config import VllmConfig, set_current_vllm_config
from hc_gated import bench
from lab1151 import graph_events

TRIAL = bench.trial
SHA = hashlib.sha256(
    Path(__file__).read_bytes() + Path(graph_events.__file__).read_bytes()
).hexdigest()


def timed(*args, **kwargs):
    return dict(clock=graph_events.CLOCK, timer_sha=SHA, **TRIAL(*args, **kwargs))


def run_hc():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    for key in ("plan", "routes"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    for key in ("weights", "inputs"):
        p.add_argument("--" + key, type=Path)
    p.add_argument("--rounds", type=int, default=24)
    for key in ("reverse", "aa", "rotate"):
        p.add_argument("--" + key, action="store_true")
    p.set_defaults(profile=False, chunk=24, part=0, parts=1)
    args = p.parse_args()
    with (
        torch.inference_mode(),
        set_current_vllm_config(VllmConfig()),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        bench.run(args)


def main():
    module = sys.argv.pop(1)
    assert module in {
        "shared_mlp.bench",
        "shared_mlp.wide_bench",
        "shared_mlp.ordered_bench",
        "shared_mlp.compiled",
        "hc_gated.bench",
    }
    dest = Path(sys.argv[1])
    if dest.exists():
        for row in map(json.loads, dest.read_text().splitlines()):
            assert row["timer_sha"] == SHA and row["clock"] == graph_events.CLOCK
    bench.sample = graph_events.sample
    bench.trial = timed
    if module == "hc_gated.bench":
        run_hc()
    else:
        runpy.run_module(module, run_name="__main__")


if __name__ == "__main__":
    main()
