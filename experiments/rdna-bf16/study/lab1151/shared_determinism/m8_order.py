"""Identify the native K sequence by comparing all circular shifts of a WMMA probe.

The cancellation error depends on the device. Derive the signature from the
known ascending, single-wave FlyDSL implementation, without assuming a unit
residual. Require exactly one matching rotation at each output element.
"""

import json
import sys
from collections import Counter

import torch
from vllm.config import VllmConfig, set_current_vllm_config

from common import dispatch
from probe import capture
from shared_determinism.m8_reference import HERE, inputs


def run(x, w):
    stock = dispatch("vllm")
    alt = dispatch(
        dict(
            kernel="prefetch",
            group_tile_m=16,
            group_tile_n=16,
            waves_m=1,
            waves_n=1,
            stage_k=64,
            stages=1,
            schedule=0,
            pad=-1,
            group_m=1,
            right_cache_modifier=0,
        )
    )
    graph, (a, b) = capture(lambda: (stock(x, w), alt(x, w)))
    count = w.shape[1] // 16
    w.zero_()
    x.fill_(1)
    signatures = []
    known = []
    for i in range(count):
        w[:, 16 * i].fill_(2**30)
        w[:, 16 * ((i + 1) % count)].fill_(-(2**30))
        w[:, 16 * ((i - 1) % count)].fill_(1)
        graph.replay()
        signatures.append(a.clone())
        known.append(b.clone())
        w[:, 16 * ((i - 1) % count)].zero_()
    known = torch.stack(known).cpu()
    actual = torch.stack(signatures).cpu()
    assert torch.equal(known, known[:, :1, :1].expand_as(known))
    keys = known[:, 0, 0]
    print("signature", keys[:6].tolist(), keys[-4:].tolist(), flush=True)
    table = {tuple(keys.roll(i, 0).tolist()): i for i in range(count)}
    assert len(table) == count
    starts = torch.tensor(
        [table[tuple(v)] for v in actual.permute(1, 2, 0)[0, ::16].tolist()]
    )
    for j, k in enumerate(starts.tolist()):
        col = actual[:, :, 16 * j : 16 * (j + 1)]
        assert torch.equal(col, keys.roll(k, 0)[:, None, None].expand_as(col))
    return dict(
        count=count,
        signature=keys.tolist(),
        blocks=starts.tolist(),
        hist=Counter(starts.tolist()),
    )


if __name__ == "__main__":
    with (
        torch.inference_mode(),
        set_current_vllm_config(VllmConfig()),
        (HERE / (sys.argv[1] + ".jsonl")).open("x") as out,
    ):
        torch.manual_seed(517843)
        x, w, _, d = inputs()
        for name, left, right in (("up", x, w), ("down", x[:, :512].contiguous(), d)):
            r = run(left, right)
            print(name, r["blocks"], flush=True)
            print(json.dumps(dict(stage=name, **r)), file=out, flush=True)
