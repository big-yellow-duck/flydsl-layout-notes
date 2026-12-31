"""Keep the M8 scalar on its native GSU path and match each K16 starting offset."""

import json
import sys

import torch
from integration import shared
from shared_mlp import wide
from vllm.config import VllmConfig, set_current_vllm_config

from probe import capture
from shared_determinism.m8_reference import HERE, inputs, mismatch, params


def make(up, stagger=True):
    config = params(up, rotate=2 if up and stagger else 0)
    if not up:
        return config
    # Drop the separate CTA range used to compute a scalar projection. The
    # reserved scalar output from wide.checked is never read.
    p, space, gates, rows, blocks, threads = config
    assert (gates, rows) == (8, 1)
    return (p, space, 0, rows, blocks - gates, threads)


def project(x, w, g, d, up, down):
    h, _ = wide.checked(True, (x, w, g), up)
    s = shared._scale(x, g)
    y = wide.checked(False, (h, d, s), down)
    return h, s, y


def test():
    torch.manual_seed(392337)
    assert torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx1151"
    x, w, g, d = inputs()

    def baseline():
        h = shared._hidden(x, w)
        s = shared._scale(x, g)
        return h, s, torch.ops.vllm.rocm_unquantized_gemm(h, d, None) * s

    base, ref = capture(baseline)
    variants = [
        capture(
            lambda stagger=stagger: project(
                x, w, g, d, make(True, stagger), make(False)
            )
        )
        for stagger in (True, False)
    ]
    for i in range(48):
        x.normal_(std=(0.1, 1.0, 5.0)[i % 3])
        w.normal_(std=2048**-0.5)
        d.normal_(std=512**-0.5)
        g.normal_(std=2048**-0.5)
        base.replay()
        counts = []
        for graph, trial in variants:
            graph.replay()
            diff = [mismatch(a, b) for a, b in zip(ref, trial, strict=True)]
            graph.replay()
            assert diff == [mismatch(a, b) for a, b in zip(ref, trial, strict=True)]
            counts.append(diff)
        print(i, counts, flush=True)
        yield dict(i=i, native=counts[0], ascending=counts[1])


if __name__ == "__main__":
    with (
        torch.inference_mode(),
        set_current_vllm_config(VllmConfig()),
        (HERE / (sys.argv[1] + ".jsonl")).open("x") as out,
    ):
        for r in test():
            print(json.dumps(r), file=out, flush=True)
