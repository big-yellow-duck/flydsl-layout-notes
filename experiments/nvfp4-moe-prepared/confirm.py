"""Alternating, equally warmed graph pairs, including amortized preparation."""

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
    measure,
    metadata,
    module,
    show,
    write,
)
from projection import code


def pair(native, cached, data):
    w, s, f, ids, x = data
    e, n, k2 = w.shape
    table = ids.new_empty(e, 256, 4)
    all_ids = torch.arange(e, device="cuda", dtype=torch.int32)
    routes = [ids] + [(ids + j * 13) % e for j in range(1, 16)]
    ref = torch.stack([native(w, s, f, r, x) for r in routes])
    out = torch.empty_like(ref)

    def build():
        cached["prepare"](
            f, all_ids, table, e, cached["fx"].Stream(torch.cuda.current_stream())
        )

    def graph(count, kind):
        def forward():
            if kind == "include":
                build()
            for i in range(count):
                if kind == "06":
                    native(w, s, f, routes[i], x, out=out[i])
                else:
                    cached["_launch_project_experts"](
                        w,
                        s,
                        f,
                        routes[i],
                        x,
                        table,
                        out[i],
                        e,
                        n,
                        k2 * 2,
                        len(ids),
                        cached["fx"].Stream(torch.cuda.current_stream()),
                    )

        g = capture(forward)
        out.fill_(float("nan"))
        if kind == "include":
            table.zero_()
        g.replay()
        assert torch.equal(out[:count].view(torch.int32), ref[:count].view(torch.int32))
        return (g,)

    build()
    result = {}
    for label, count, mode in [
        ("steady", 1, "cached"),
        ("single", 1, "include"),
        ("reuse16", 16, "include"),
    ]:
        graphs = {"06": graph(count, "06"), "cache": graph(count, mode)}
        result[label] = measure(graphs, 20, warm=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    sources = [FORMAT, Path(__file__), HERE / "common.py", HERE / "projection.py"]
    report = {
        "device": metadata(),
        "sources": {p.name: digest(p) for p in sources},
        "cases": [],
    }
    with tempfile.TemporaryDirectory() as tmp:
        native = module(Path(tmp) / "native.py", FORMAT.read_text())["project_experts"]
        cached = module(Path(tmp) / "cache.py", code(0, 0, "", False))
        for i, (model, (h, mid, e, top)) in enumerate(SHAPES.items()):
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
                    result = pair(native, cached, (w, s, f, ids, x))
                    key = f"{model}/{'gate_up' if gate else 'down'}/{pattern}"
                    print(key, show(result["single"]), flush=True)
                    report["cases"].append(
                        {"case": key, "seed": seed, "ids": ids.tolist(), **result}
                    )
                    write(args.output, report)


if __name__ == "__main__":
    main()
