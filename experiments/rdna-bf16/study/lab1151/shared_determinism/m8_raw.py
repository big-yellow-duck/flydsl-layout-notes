"""Check each separate BF16 shared projection and locate the first rounding change."""

import json
import sys

import torch
from common import dispatch
from shared_determinism.m8_reference import HERE, inputs, mismatch, params
from vllm.config import VllmConfig, set_current_vllm_config

from probe import capture
from shared_mlp import wide


def first():
    x, w, g, d = inputs()
    stock = dispatch("vllm")
    alt = dispatch(
        {
            "kernel": "prefetch",
            "group_tile_m": 16,
            "group_tile_n": 16,
            "waves_m": 1,
            "waves_n": 1,
            "stage_k": 64,
            "stages": 1,
            "schedule": 0,
            "pad": -1,
            "group_m": 1,
            "right_cache_modifier": 0,
        }
    )

    def generate():
        a = stock(x, w)
        b = alt(x, w)
        h0 = x.new_empty(8, 512)
        h1 = torch.empty_like(h0)
        torch.ops._C.silu_and_mul(h0, a)
        torch.ops._C.silu_and_mul(h1, b)
        h2, _ = wide.checked(True, (x, w, g), params(True))
        return (a, b, h0, h1, h2, stock(h0, d), alt(h0, d))

    graph, out = capture(generate)
    a, b, _h0, _h1, _h2, _, _ = out
    for i in range(8):
        x.normal_()
        w.normal_(std=2048**-0.5)
        graph.replay()
        changed = (
            (a.view(torch.int16) != b.view(torch.int16))
            .reshape(8, -1, 16)
            .sum(dim=(0, 2))
        )
        yield {
            "phase": "raw",
            "i": i,
            "diff": [
                mismatch(out[j], out[k]) for j, k in [(0, 1), (2, 3), (3, 4), (5, 6)]
            ],
            "where": changed.nonzero().flatten().tolist(),
            "row": (a != b).sum(1).tolist(),
        }
    for mag in (2**30, 2**21, 2**23, 2**24, 2**25):
        x.fill_(1)
        for inds in [
            (0, 1, 127),
            (0, 1, 2),
            (125, 126, 127),
            (0, 127, 1),
            (1, 0, 127),
            (0, 1, 3),
        ]:
            w.zero_()
            for ind, val in zip(inds, (mag, -mag, 1), strict=True):
                w[:, 16 * ind].fill_(val)
            graph.replay()
            yield {
                "phase": "probe",
                "mag": mag,
                "idxs": inds,
                "stock": a[0, ::16].tolist()[:8],
                "wmma": b[0, ::16].tolist()[:8],
            }


if __name__ == "__main__":
    with (
        torch.inference_mode(),
        set_current_vllm_config(VllmConfig()),
        (HERE / (sys.argv[1] + ".jsonl")).open("x") as out,
    ):
        torch.manual_seed(517843)
        for r in first():
            print(json.dumps(r), file=out, flush=True)
            print(r, flush=True)
