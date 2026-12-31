"""Apply the lab's delimited ROCm counter capture to private paired controls."""

import argparse
from types import SimpleNamespace
from unittest.mock import patch

import torch
from vllm.config import VllmConfig, set_current_vllm_config

import pmc
from common import dispatch

from .validate import ROOT, choose


def profile_dispatch(spec):
    if isinstance(spec, dict) and (
        spec["kernel"] == "epilogue"
        or spec.get("schedule")
        and spec["kernel"] == "vector_store"
    ):
        return choose(spec)
    return dispatch(spec)


def synchronous(fn):
    # The first graph-counter run stalled on the legacy prefetch control.
    # Delimit the warmed ordinary launch, synchronized by pmc.run every time.
    fn()
    out = fn()
    torch.cuda.synchronize()
    return SimpleNamespace(replay=fn), out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("plan")
    p.add_argument("--ids", default="111,112")
    p.add_argument("--ms", default="512,8192")
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--graph", action="store_true")
    args = p.parse_args()
    args.routes = None
    args.specs = str(ROOT / (args.plan + ".json"))
    assert "/" not in args.tag and "/" not in args.plan
    print("Graph replays" if args.graph else "Synchronous calls", args.reps, "per case")
    with (
        torch.inference_mode(),
        set_current_vllm_config(VllmConfig()),
        patch.object(pmc, "RUNS", ROOT),
        patch.object(pmc, "dispatch", profile_dispatch),
        patch.object(pmc, "capture", pmc.capture if args.graph else synchronous),
    ):
        pmc.run(args)
