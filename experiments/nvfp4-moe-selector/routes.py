"""Independent draws and held-out routed workloads for the selector checks."""

import csv

import numpy as np

from sweep import HERE, bench, torch

LOCAL = HERE.parents[2] / ".tuning/nvfp4-moe"
QWEN4 = HERE.parent / "qwen4-bf16-comparison/routing/replays"


def traces():
    for folder in ("queue1", "small", "int4"):
        with (QWEN4 / folder / "manifest.csv").open() as f:
            for entry in csv.DictReader(f):
                label = folder + "/" + entry["case"]
                yield label, "Qwen4", int(entry["m"]), QWEN4 / (label + ".npz")
    with (LOCAL / "replays.csv").open() as f:
        for entry in csv.DictReader(f):
            if entry["source"] == "qwen3_nvfp4":
                yield (
                    "q3/" + entry["case"],
                    "Qwen3",
                    int(entry["m"]),
                    LOCAL / entry["replay"],
                )


def load(path):
    with np.load(path) as f:
        return (
            torch.from_numpy(f["topk_weights"]).cuda().contiguous(),
            torch.from_numpy(f["topk_ids"]).cuda().contiguous(),
        )


def skew(model, m, seed):
    # Add persistent per-expert bias before each token picks distinct experts.
    _, _, e, k = bench.SHAPES[model]
    rng = torch.Generator(device="cpu").manual_seed(seed)
    scores = torch.randn(m, e, generator=rng) + torch.randn(e, generator=rng)
    values, ids = scores.topk(k)
    return values.softmax(1).cuda(), ids.int().cuda()
