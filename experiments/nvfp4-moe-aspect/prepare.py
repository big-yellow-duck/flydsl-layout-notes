"""Optional JIT warm-up, with inactive tiles. No timings in this program."""

import argparse
import tempfile
from pathlib import Path

import torch
from panels import TEST, TOKENS, TOP, TRAIN, E, build, layouts


def workspace(base, t, h, i):
    return {
        key: torch.empty(size, device="cuda", dtype=dtype)
        for key, size, dtype in base["_workspace_spec"]((t, h, E, i, TOP))
    }


def project(base, fn, t, gate, a, w, s, table, coeff, ids, work, n, k):
    stream = base["fx"].Stream(torch.cuda.current_stream())
    act = base["_gate_activation"]("silu") if gate else base["DOWN"]
    out = work["activated" if gate else "parts"]
    if t == 8:
        fn(
            a,
            w,
            s,
            table,
            coeff,
            ids,
            t * TOP,
            E,
            out,
            n,
            k,
            TOP,
            act,
            True,
            True,
            stream,
        )
    else:
        tiles = work["tiles"]
        fn(
            a,
            w,
            s,
            table,
            coeff,
            work["sorted_ids"],
            tiles,
            tiles,
            work["total"],
            out,
            n,
            k,
            TOP,
            act,
            True,
            32,
            False,
            False,
            len(tiles),
            stream,
        )


def warm(base, opts, h, i):
    # No expert is active, so no uninitialized weight or input is read.
    for t in TOKENS:
        work = workspace(base, t, h, i)
        if "total" in work:
            work["total"].zero_()
        ids = torch.full((t * TOP,), -1, dtype=torch.int32, device="cuda")
        coeff = torch.zeros_like(ids, dtype=torch.float32)
        table = ids.new_empty(E, 256, 4)
        x = torch.empty((t, h), device="cuda", dtype=torch.bfloat16)
        for gate, n, k in [(True, i, h), (False, h, i)]:
            rows = n * (2 if gate else 1)
            for key, (_, width) in layouts(rows, k).items():
                w = ids.new_empty(E, rows * k // width, width // 2, dtype=torch.uint8)
                s = ids.new_empty(E, rows * k // width, width // 16, dtype=torch.uint8)
                project(
                    base,
                    opts[key][t],
                    t,
                    gate,
                    x if gate else work["activated"],
                    w,
                    s,
                    table,
                    coeff,
                    ids,
                    work,
                    n,
                    k,
                )
            torch.cuda.synchronize()
            print(h, i, t, gate, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=int)
    parser.add_argument("workers", type=int)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        base, opts = build(Path(tmp))
        for h, i in (TRAIN + TEST)[args.index :: args.workers]:
            warm(base, opts, h, i)
