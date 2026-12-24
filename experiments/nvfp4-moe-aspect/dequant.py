"""Measure prepared layouts through the format 03 BF16 store, without a dot."""

import argparse
import json
import sys
import tempfile
from pathlib import Path
from statistics import median

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [
    str(HERE.parent / name)
    for name in ("nvfp4-moe-format", "nvfp4-moe-prepared", "nvfp4-moe-ownership")
]

from common import digest, metadata, module, panel
from measure import SHAPES, TRACK, time_case
from options import alignment

LESSON = TRACK / "03-wide-loads/solution.py"


def build(folder, label):
    code = LESSON.read_text()
    if label == "native":
        return module(folder / "original.py", code)
    tn, tk = map(int, label.split("x"))
    code = code.replace("_decode_experts(", f"_decode_experts_{label}(")
    start = code.index("        src = fx.slice(byte_tiles,")
    end = code.index("        dst = fx.slice(dst_tiles,", start)
    code = (
        code[:start]
        + f"""        slab = (row // {tn} * (K // {tk}) + first // {tk}) * {tn} + row % {tn}
        src = fx.slice(byte_tiles, (0, None, slab, (first % {tk}) // 4))
        key_src = fx.slice(scale_tiles, (0, None, slab, (first % {tk}) // 16))
"""
        + code[end:]
    )
    # Keep the public shape checks and logical grid. Only change the
    # source views seen by the kernel. The destination remains row-major.
    launch = code.index(
        "            packed,\n            scales,",
        code.index("with torch.cuda.device(packed.device):"),
    )
    code = code[:launch] + code[launch:].replace(
        "            packed,\n            scales,",
        f"""            packed.view(e,-1,{tk // 2}),
            scales.view(e,-1,{tk // 16}),""",
        1,
    )
    return module(folder / f"reader{label}.py", code)


def prepare(tensor, label, unit):
    if label == "native":
        return tensor
    tn, tk = map(int, label.split("x"))
    data, convert, pad = panel(tensor, tn, tk // unit)
    assert pad == 0
    convert()
    return data.view_as(tensor)


def run(mods, model, role, e, top, n, k, seed):
    kw = {
        "device": "cuda",
        "generator": torch.Generator(device="cuda").manual_seed(seed),
    }
    w = torch.randint(256, (e, n, k // 2), dtype=torch.uint8, **kw)
    s = torch.randint(1, 127, (e, n, k // 16), dtype=torch.uint8, **kw)
    factors = (0.25 + torch.rand(e, **kw)) / k**0.5
    ids = torch.randperm(e, dtype=torch.int32, **kw)[:top]
    choice = alignment(k)
    prepared = {
        p: (prepare(w, p, 2), prepare(s, p, 16))
        for p in dict.fromkeys(("native", "64x64", choice))
    }
    for pattern, routes in [("distinct", ids), ("repeated", ids.repeat(2))]:
        ref = mods["native"]["_reference"](w, s, factors, routes)
        methods = {
            p: lambda out, p=p, routes=routes: mods[p]["decode_experts"](
                *prepared[p], factors, routes, out=out
            )
            for p in prepared
        }
        us = time_case(methods, ref, warm=True)
        print(
            model,
            role,
            pattern,
            {p: round(median(ts), 2) for p, ts in us.items()},
            flush=True,
        )
        yield {
            "model": model,
            "role": role,
            "e": e,
            "n": n,
            "k": k,
            "seed": seed,
            "pattern": pattern,
            "routes": routes.tolist(),
            "choice": choice,
            "us": us,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    paths = [
        LESSON,
        Path(__file__),
        *(Path(sys.modules[m].__file__) for m in ("common", "measure", "options")),
    ]
    doc = {
        "sources": {p.name: digest(p) for p in paths},
        "device": metadata(),
        "cases": [],
    }
    with tempfile.TemporaryDirectory() as tmp:
        mods = {p: build(Path(tmp), p) for p in ("native", "64x64", "32x128", "32x64")}
        for j, (model, h, i, e, top) in enumerate(SHAPES):
            for role, n, k in [("gate", 2 * i, h), ("down", h, i)]:
                doc["cases"].extend(
                    run(
                        mods, model, role, e, top, n, k, 1770 + 2 * j + (role == "down")
                    )
                )
                args.output.write_text(json.dumps(doc, indent=1) + "\n")


if __name__ == "__main__":
    main()
