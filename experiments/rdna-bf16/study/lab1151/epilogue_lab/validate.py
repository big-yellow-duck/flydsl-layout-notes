"""Use the lab's original graph runner and gates with private dispatch only."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch
from vllm.config import VllmConfig, set_current_vllm_config

import evaluate
from common import dispatch

from .trial import EpiConfig, matmul_prefetch

ROOT = Path(__file__).resolve().parent


def choose(spec):
    if isinstance(spec, dict) and spec.get("kernel") == "vector_store":
        from .vector_store import VectorStoreConfig, matmul_vector_store

        config = VectorStoreConfig(**{q: v for q, v in spec.items() if q != "kernel"})
        return lambda x, w: matmul_vector_store(x, w, config)
    if isinstance(spec, dict) and spec.get("kernel") == "epilogue":
        config = EpiConfig(**{k: v for k, v in spec.items() if k != "kernel"})
        return lambda x, w: matmul_prefetch(x, w, config)
    return dispatch(spec)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("plan")
    p.add_argument("--rounds", type=int, default=24)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--full", action="store_true")
    p.set_defaults(
        caller="vllm",
        torch=False,
        random=False,
        duplicate=True,
        prior=True,
        skip_repeat=False,
        adaptive=False,
    )
    args = p.parse_args()
    assert all(Path(name).name == name for name in (args.tag, args.plan))
    with (
        torch.inference_mode(),
        set_current_vllm_config(VllmConfig()),
        torch.cuda.stream(torch.cuda.Stream()),
        patch.object(evaluate, "RUNS", ROOT),
        patch.object(evaluate, "dispatch", choose),
    ):
        evaluate.process(args)


if __name__ == "__main__":
    main()
