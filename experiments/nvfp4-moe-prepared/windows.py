"""Check K128 gate/up interleaving and rotate small calls over distinct banks."""

import argparse
import math
import tempfile
from pathlib import Path

import torch
from common import (
    HERE,
    MOE,
    SHAPES,
    capture,
    digest,
    measure,
    metadata,
    module,
    panel,
    show,
    write,
)
from layer import ACT, CASES, fixture
from readers import generate, pitch

METHODS = ("11", "cache", "gate", "down", "both", "weights", "scales", "window")


def window_reader(h, i):
    # Keep the gate-only reader's physical row size. Substitute the row
    # mapping for [expert, channel, K128 window, gate-or-up, bytes].
    assert h % 128 == 0
    code = generate("gate", h, i).replace(f"_gate_{h}_{i}", f"_window_{h}_{i}")
    for col, n in [("col", 4), ("column", 4)]:
        start = f"({col} // 16 * {h // 128} +"
        end = f") * 16 + {col} % 16 if PAIR"
        assert code.count(start) == code.count(end) == n
        code = code.replace(start, f"({col} % N * {h // 128} +")
        code = code.replace(end, f") * 2 + {col} // N if PAIR")
    return code


def windows(tensor, width):
    e, n, k = tensor.shape
    src = tensor.view(e, 2, n // 2, k // width, width).permute(0, 2, 3, 1, 4)
    out = torch.empty_like(tensor)
    return out, lambda: out.view_as(src).copy_(src)


def run(mods, model, t):
    tensors, seed, trace = fixture(model, t)
    x, w1, w2, s1, s2, g1, g2, wt, ids = tensors
    h, i, e, _top = SHAPES[model]
    unique = int(ids.unique().numel())
    copies = math.ceil(64 * 2**20 / (unique * 3 * i * h * 9 // 16))
    stock = mods["11"]
    activation = ACT.get(model, "silu")
    backups = ids.clone()
    modified = ids.roll(1, 1)
    modified[:, 0] = -1
    modified[:, 1] = e
    modified[:, 2] = modified[:, 3]
    modified[:, 4] = (modified[:, 4] + 1) % e
    outputs = [torch.empty_like(x) for _ in range(copies)]
    refs = [
        stock["moe_nvfp4"](*tensors[:-1], r, activation=activation)
        for r in [backups, modified]
    ]
    banks = []
    conversions = []
    for j in range(copies):
        base = [w1, w2, s1, s2, g1, g2]
        if j:
            base = [u.clone() for u in base]
        tiled = []
        for a, k, unit in zip(base[:4], (h, i, h, i), (2, 2, 16, 16), strict=True):
            arr, convert, pad = panel(a, 16, pitch("ws128", k) // unit)
            assert pad == 0
            convert()
            tiled.append(arr.view_as(a))
        win = list(base)
        for idx, unit in ((0, 2), (2, 16)):
            win[idx], convert = windows(base[idx], 128 // unit)
            conversions.append(convert)
        table = ids.new_empty(2 * e, 256, 4)
        banks.append((base, tiled, win, table))

    def prepare():
        for fn in conversions:
            fn()
        for base, _, _, table in banks:
            stock["_launch_palette_impl"](
                *base[-2:],
                table,
                ids.view(-1),
                e,
                e,
                False,
                stock["fx"].Stream(torch.cuda.current_stream()),
            )

    setup = capture(prepare)
    setup.replay()
    graphs = {}
    for name, m in mods.items():

        def forward(m=m, name=name):
            for out, (base, tiled, win, table) in zip(outputs, banks, strict=True):
                operands = list(base)
                if name == "window":
                    operands = win
                elif name not in ("11", "cache"):
                    for index in {
                        "gate": (0, 2),
                        "down": (1, 3),
                        "both": range(4),
                        "weights": (0, 1),
                        "scales": (2, 3),
                    }[name]:
                        operands[index] = tiled[index]
                kwargs = {} if name == "11" else {"prepared": table}
                m["moe_nvfp4"](
                    x, *operands, wt, ids, activation=activation, out=out, **kwargs
                )

        graphs[name] = (capture(forward),)
        for routes, ref in zip((modified, backups), refs[::-1], strict=True):
            ids.copy_(routes)
            for out in outputs:
                out.fill_(float("nan"))
            graphs[name][0].replay()
            assert all(torch.equal(out, ref) for out in outputs), name
    samples = measure(graphs, 24, warm=True)
    samples = {k: [x / copies for x in v] for k, v in samples.items()}
    costs = measure({"window": (setup,)}, 5)
    print(model, t, copies, show(samples), flush=True)
    return {
        "case": f"{model}/{t}",
        "trace": trace,
        "seed": seed,
        "copies": copies,
        "active": unique,
        "steady": samples,
        "window_setup_us": [t / copies for t in costs["window"]],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    sources = [
        MOE,
        Path(__file__),
        *(HERE / f"{n}.py" for n in ["readers", "layer", "common"]),
    ]
    report = {
        "device": metadata(),
        "sources": {p.name: digest(p) for p in sources},
        "cases": [],
    }
    with tempfile.TemporaryDirectory() as tmp:
        for model, tokens in CASES.items():
            h, i, _, _ = SHAPES[model]
            mods = {
                n: module(
                    Path(tmp) / f"{model}_{n}.py",
                    window_reader(h, i) if n == "window" else generate(n, h, i),
                )
                for n in METHODS
            }
            for t in tokens:
                report["cases"].append(run(mods, model, t))
                write(args.output, report)


if __name__ == "__main__":
    main()
