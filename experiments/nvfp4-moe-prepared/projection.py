"""Compare the original format 06 with expert-indexed prepared projections."""

import argparse
import tempfile
from pathlib import Path

import torch
from common import (
    FORMAT,
    HERE,
    SHAPES,
    capture,
    digest,
    interleave,
    measure,
    metadata,
    module,
    panel,
    show,
    write,
)

PANELS = [(64, 64), (16, 64), (16, 128), (16, 256), (32, 128), (64, 128)]


def code(tn, tk, tiled, paired):
    s = FORMAT.read_text()
    s = s[: s.index("def project_experts(")]
    s = s.replace(
        "palette = fx.slice(table, (route,", "palette = fx.slice(table, (safe,"
    )
    start = s.index("    _palette_impl(factors, routes, table, E).launch")
    end = s.index("    _project_experts(packed", start)
    s = (
        s[:start]
        + s[end:]
        + """
@flyc.jit
def prepare(factors, routes, table, E: fx.Constexpr, stream: fx.Stream):
    _palette_impl(factors, routes, table, E).launch(
        grid=(E, 1, 1), block=(256, 1, 1), stream=stream
    )
"""
    )
    s = s.replace("blocks, palette, row, group)", "blocks, palette, row, group, N, K)")
    row = "(row % (N // 2)) * 2 + row // (N // 2)" if paired else "row"
    args = "row, group"
    if tiled:
        slab = f"((row // {tn}) * ((K + {tk - 1}) // {tk}) + group // {tk // 16}) * {tn} + row % {tn}"
        args = f"{slab}, group % {tk // 16}"
    for name, char in [("byte_tiles", "w"), ("scale_tiles", "s")]:
        before = f"fx.slice({name}, (0, None, row, group))"
        indices = args if char in tiled else f"{row}, group"
        assert before in s
        s = s.replace(before, f"fx.slice({name}, (0, None, {indices}))")
    return s


def layouts(gate):
    yield "cache", 0, 0, "", False
    for tn, tk in PANELS:
        for which in ("w", "s", "ws"):
            yield f"{which}{tn}x{tk}", tn, tk, which, False
    if gate:
        yield "pair", 0, 0, "", True


def test_case(mods, data, gate, rounds):
    w, s, f, ids, x = data
    e, n, k2 = w.shape
    k = k2 * 2
    out = torch.empty((len(ids), n), device="cuda", dtype=torch.float32)
    native = mods["06"]["project_experts"]
    ref = native(*data)
    assert torch.isfinite(ref).all()
    backup = ids.clone()
    other = backup.roll(1)
    other[0] = -1
    other[1] = e
    other[-1] = (other[-1] + 1) % e
    changed = native(w, s, f, other, x)
    forward = {"06": (capture(lambda: native(*data, out=out)),)}
    setup = {}
    bytes_added = {}
    cache = mods["cache"]

    def stream():
        return cache["fx"].Stream(torch.cuda.current_stream())

    table = ids.new_empty(e, 256, 4)
    all_ids = torch.arange(e, device="cuda", dtype=torch.int32)

    def build():
        cache["prepare"](f, all_ids, table, e, stream())

    storage = {}
    for name, tn, tk, which, pair in layouts(gate):
        copies = []
        operands = []
        extra = table.nbytes
        for label, tensor, unit in (("w", w, 2), ("s", s, 16)):
            if label in which or pair:
                key = (label, tn, tk)
                if key not in storage:
                    storage[key] = (
                        interleave(tensor) if pair else panel(tensor, tn, tk // unit)
                    )
                tensor, copy, pad = storage[key]
                copies.append(copy)
                extra += pad
            operands.append(tensor)
        bytes_added[name] = extra

        def convert(copies=copies):
            for copy in copies:
                copy()
            build()

        def run(name=name, operands=operands):
            mods[name]["_launch_project_experts"](
                *operands, f, ids, x, table, out, e, n, k, len(ids), stream()
            )

        setup[name] = (capture(convert),)
        forward[name] = (capture(run),)
        assert torch.equal(out.view(torch.int32), ref.view(torch.int32)), name
        table.zero_()
        setup[name][0].replay()
        for routes, expected in ((other, changed), (backup, ref)):
            ids.copy_(routes)
            out.fill_(float("nan"))
            forward[name][0].replay()
            assert torch.equal(out.view(torch.int32), expected.view(torch.int32)), name
    steady = measure(forward, rounds, repeats=4)
    setup_us = measure(setup, 5)
    cold = measure(
        {name: setup.get(name, ()) + chain for name, chain in forward.items()}, 6
    )
    return {
        "steady": steady,
        "setup": setup_us,
        "single": cold,
        "extra_bytes": bytes_added,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--models", nargs="+", default=list(SHAPES))
    args = p.parse_args()
    sources = [FORMAT, Path(__file__), HERE / "common.py"]
    report = {
        "device": metadata(),
        "sources": {p.name: digest(p) for p in sources},
        "cases": [],
    }
    with tempfile.TemporaryDirectory() as tmp:
        mods = {"06": module(Path(tmp) / "native.py", FORMAT.read_text())}
        for name, *spec in layouts(True):
            mods[name] = module(Path(tmp) / f"{name}.py", code(*spec))
        for i, (model, (h, mid, e, top)) in enumerate(SHAPES.items()):
            if model not in args.models:
                continue
            for gate, n, k in [(True, 2 * mid, h), (False, h, mid)]:
                seed = 1770 + 2 * i + int(not gate)
                gen = torch.Generator(device="cuda").manual_seed(seed)
                kw = {"device": "cuda", "generator": gen}
                w = torch.randint(256, (e, n, k // 2), dtype=torch.uint8, **kw)
                s = torch.randint(1, 127, (e, n, k // 16), dtype=torch.uint8, **kw)
                f = (0.25 + torch.rand(e, **kw)) / k**0.5
                perm = torch.randperm(e, dtype=torch.int32, **kw)[:top]
                for pattern, ids in [("distinct", perm), ("repeated", perm.repeat(2))]:
                    x = torch.randn((len(ids), k), dtype=torch.bfloat16, **kw)
                    result = test_case(
                        mods, (w, s, f, ids, x), gate, 42 if gate else 40
                    )
                    key = f"{model}/{'gate_up' if gate else 'down'}/{pattern}"
                    print(key, show(result["steady"]), flush=True)
                    report["cases"].append(
                        dict(case=key, seed=seed, ids=ids.tolist(), **result)
                    )
                    write(args.output, report)


if __name__ == "__main__":
    main()
