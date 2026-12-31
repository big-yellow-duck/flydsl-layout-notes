"""Identify the native shared-expert order for eight gfx1151 rows.

Use K16 cancellation probes and compare actual BF16 inputs to stock at the
hidden and output boundaries. This experiment deliberately keeps the N=1
gate on the same native path.
"""

import argparse
import json
from pathlib import Path

import torch
from integration import shared
from shared_mlp import wide
from vllm.config import VllmConfig, set_current_vllm_config

from common import dispatch
from probe import capture
from wmma_order import detect

HERE = Path(__file__).resolve().parent


def params(up, rotate=0):
    return wide.parameters(
        8,
        up,
        wide.Matrix(bm=16, bn=16, waves_k=1, unroll=4 if up else 2, rotate=rotate),
        512,
    )


def mismatch(a, b):
    assert (
        a.shape == b.shape
        and a.dtype == b.dtype
        and torch.isfinite(a).all()
        and torch.isfinite(b).all()
    )
    return int((a.view(torch.int16) != b.view(torch.int16)).sum())


def inputs():
    def tensor(n, k, p):
        return torch.randn(n, p, device="cuda", dtype=torch.bfloat16)[:, :k]

    return (
        tensor(8, 2048, 2048),
        tensor(1024, 2048, 2112),
        tensor(1, 2048, 2112),
        tensor(2048, 512, 512),
    )


def trial():
    torch.manual_seed(392337)
    assert torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx1151"
    x, w, g, d = inputs()
    control = dispatch("vllm")
    for name, act, wt in (("up", x, w), ("down", x[:, :512].contiguous(), d)):
        graph, raw = capture(lambda act=act, wt=wt: control(act, wt))
        data, _, _ = detect(act, wt, graph, raw)
        print(name, data, flush=True)
        yield {"stage": name, **data}

    def baseline():
        h = shared._hidden(x, w)
        s = shared._scale(x, g)
        return h, s, control(h, d) * s

    def alt():
        h, s = wide.checked(True, (x, w, g), params(True))
        return (
            h,
            s,
            wide.checked(False, (h, d, ref[1]), params(False)),
            wide.checked(False, (ref[0], d, ref[1]), params(False)),
        )

    base, ref = capture(baseline)
    other, test = capture(alt)
    for i in range(12):
        x.normal_(std=(0.1, 1.0, 5.0)[i % 3])
        w.normal_(std=2048**-0.5)
        d.normal_(std=512**-0.5)
        g.normal_(std=2048**-0.5)
        base.replay()
        other.replay()
        diff = [mismatch(a, b) for a, b in zip((*ref, ref[-1]), test, strict=True)]
        print(i, diff, flush=True)
        yield {
            "stage": "random",
            "i": i,
            "hidden": diff[0],
            "gate": diff[1],
            "full_native_gate": diff[2],
            "down_only": diff[3],
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    args = p.parse_args()
    with (
        torch.inference_mode(),
        set_current_vllm_config(VllmConfig()),
        (HERE / (args.tag + ".jsonl")).open("x") as out,
    ):
        for row in trial():
            print(json.dumps(row), file=out, flush=True)
