"""Time the new functionality at a common BF16-token-to-BF16-token boundary."""

import argparse
import math
import time
from pathlib import Path

import torch
from common import MOE, append, device, digest, error, lesson, paired


def full(base, gate, final, index, x, w1, w2, s1, s2, g1, g2, wt, ids, act):
    t, h = x.shape
    if index == 1:
        both = base.routed_matmul(x, ids, w1, s1, g1)
        mid = final._gate_reference(both, final._gate_activation(act))
    elif index == 2:
        mid = gate.gate_up(x, ids, w1, s1, g1, activation=act)
    else:
        return final.moe_nvfp4(x, w1, w2, s1, s2, g1, g2, wt, ids, activation=act)
    parts = base.routed_matmul(mid.flatten(0, 1), ids.reshape(-1, 1), w2, s2, g2)
    weighted = parts.reshape(t, -1, h) * wt.unsqueeze(-1)
    return weighted.bfloat16().float().sum(1).bfloat16()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--lessons", type=Path, default=MOE)
    parser.add_argument("--rounds", type=int, default=20)
    args = parser.parse_args()
    modules = [lesson(MOE, 1), lesson(args.lessons, 2), lesson(args.lessons, 3)]
    append(
        args.out,
        {"device": device(), "modules": [digest(mod.__file__) for mod in modules]},
    )
    final = modules[-1]
    for t in (1, 32, 257):
        h, e, i, top = 512, 16, 256, 2
        x, w1, w2, s1, s2, g1, g2, wt, ids = final.make_inputs(t, h, e, i, top)
        if t > 1:
            ids[1] = ids[1, 0].item()
            ids[-1] = -1
            x[0] = 0
        active = ids[ids >= 0].unique().numel()
        copies = math.ceil(64 * 2**20 / (active * h * i * 3 * 9 // 16))
        weights = (w1, w2, s1, s2, g1, g2)
        banks = [weights] + [
            tuple(v.clone() for v in weights) for _ in range(copies - 1)
        ]
        for act in ("silu", "gelu_tanh", ("situ", 7.0, 7.0)):
            expected = final.reference(x, *weights, wt, ids, activation=act)
            checks = []
            for j in range(3):
                actual = full(*modules, j + 1, x, *weights, wt, ids, act)
                checks.append(error(actual, expected))
            for j in (1, 2):
                samples = {j: [], j + 1: []}
                for step in range(args.rounds + 2):
                    for index in (j, j + 1) if step % 2 == 0 else (j + 1, j):
                        torch.cuda.synchronize()
                        start = time.perf_counter_ns()
                        for bank in banks:
                            out = full(*modules, index, x, *bank, wt, ids, act)
                        torch.cuda.synchronize()
                        us = (time.perf_counter_ns() - start) / 1e3 / copies
                        if step >= 2:
                            samples[index].append(us)
                error(out, expected)
                stats = paired(samples[j], samples[j + 1])
                print(t, act, j, stats, flush=True)
                append(
                    args.out,
                    {
                        "t": t,
                        "shape": [h, i, e, top],
                        "act": act,
                        "copies": copies,
                        "checks": checks,
                        "base": j,
                        "us": samples,
                        "paired": stats,
                    },
                )


if __name__ == "__main__":
    main()
