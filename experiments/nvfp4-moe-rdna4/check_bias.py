"""Test the scaled FP8 mapping against all checkpoint byte combinations."""

import argparse
from pathlib import Path

import torch
from bias import encode
from common import append, capture, device, digest, error, load
from edges import poison


def samples():
    def panel(width):
        return 32, width, 64, 16, 16, 4612, 1

    yield "dot", (1, 1, 32, -1), (0, 1, 4, 1), True
    yield "wave", (16, 24862, False, 8), (48, 28317, False, 2), False
    yield "panel", panel(64), panel(128), False
    yield "held", panel(64), (*panel(128)[:6], 1 + (11 << 64)), False


def calculate(variant, mod, args, shape, gate, down, direct, reference):
    plan = mod.Plan(encode(gate, variant), encode(down, variant), direct, 0)
    spec = mod._workspace_spec(shape, plan)
    ws = {name: torch.empty(size, device="cuda", dtype=dt) for name, size, dt in spec}
    out = torch.empty_like(args[0])

    def call():
        mod.moe_nvfp4(*args, out=out, workspace=ws, config=plan)

    graph = capture(call)
    ran = []
    for test in ("ramp", "halves", "random"):
        x, w1, w2 = args[:3]
        for w in (w1, w2):
            if test == "ramp":
                w.view(-1, 256).copy_(torch.arange(256, device=x.device, dtype=w.dtype))
            elif test == "halves":
                # 0x01 and 0x09 encode +/-0.5 and become FP8 subnormals
                # in this representation. Check both nibbles of every byte.
                w.fill_(17)
                w[:, ::2, ::2] = 153
                w[:, 1::3, 1::2] = 145
            else:
                w.copy_(torch.randint_like(w, 256))
        poison(ws)
        out.fill_(float("nan"))
        graph.replay()
        if not variant:
            reference.append(mod.reference(*args))
        ran.append(out.clone())
    return ran


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    if args.out.exists():
        raise ValueError("Use a new output file")
    mod = load(args.source)
    append(
        args.out,
        {"device": device(), "driver": digest(__file__), "source": digest(args.source)},
    )
    shape = (33, 512, 8, 256, 8)
    data = mod.make_inputs(*shape)
    data[0][0].zero_()
    data[-1][1::7, 0] = -1
    data[-1][::5, 4] = 8
    for label, gate, down, direct in samples():
        control = []
        for method in range(4):
            torch.cuda.manual_seed(7331)
            actual = calculate(method, mod, data, shape, gate, down, direct, control)
            if not method:
                for x, y in zip(actual, control, strict=True):
                    error(x, y)
                control = actual
            checks = [error(x, y) for x, y in zip(actual, control, strict=True)]
            same = [torch.equal(x, y) for x, y in zip(actual, control, strict=True)]
            append(
                args.out,
                {
                    "projection": label,
                    "method": method,
                    "checks": checks,
                    "equal": same,
                },
            )
            assert all(same), (label, method, checks)
            print(label, method, "matched", flush=True)


if __name__ == "__main__":
    main()
