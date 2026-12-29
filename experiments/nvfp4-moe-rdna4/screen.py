"""Screen projections separately. Only complete paired runs can promote a lesson."""

import argparse
import statistics
from pathlib import Path

import torch
from common import SHAPES, append, capture, device, digest, inputs, load, measure


def dots(k, gate, grouped):
    for rows in [2, 4, 6, 8] if grouped else [1]:
        for steps in (1, 2, 4, 8):
            if k % (16 * steps) or steps * rows > 32:
                continue
            limit = k // (16 * steps)
            for sub in (1, 2, 4, 8, 16, 32):
                if limit % sub or sub * steps < (4 if gate else 2):
                    continue
                if grouped and (
                    sub * steps > (64 if gate else 32) or (rows > 4 and sub < 4)
                ):
                    continue
                yield rows, steps, sub, 0


def projection(mod, args, model, m, case, gate, layouts):
    x, banks, wt, ids, act, counts, seed = case
    h, i, e, top = SHAPES[model]
    n, k = (i, h) if gate else (h, i)
    direct = args.kind.startswith("direct")
    p = 0 if gate else 1
    r = m * top
    stream = mod.fx.Stream(torch.cuda.current_stream())
    order, tiles, total = ids.flatten(), ids.flatten(), ids.flatten()
    weights = wt.flatten()
    activation = mod._gate_activation(act) if gate else mod.DOWN
    if not gate:
        # Only the projection screen uses a surrogate for post-activation inputs.
        x = torch.randn(
            (r, k),
            device="cuda",
            dtype=torch.bfloat16,
            generator=torch.Generator(device="cuda").manual_seed(seed + 1),
        )
    codes = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    sx = torch.empty(len(x), device="cuda")
    mod._launch_quantize_impl(x, codes, sx, k, True, stream)
    out = torch.empty((r, n), device="cuda", dtype=torch.bfloat16)
    wide = (
        torch.empty((r, 2 * n), device="cuda", dtype=torch.bfloat16)
        if gate and any(len(c) == 7 and c[5] & 32 for c in layouts)
        else None
    )
    keep = {}
    graphs = {}
    for config in layouts:
        rows = config[0]
        if not direct:
            if rows not in keep:
                storage = {
                    key: torch.empty(shape, device="cuda", dtype=dtype)
                    for key, shape, dtype in mod._workspace_spec(
                        (m, h, e, i, top), mod.Plan(config, config)
                    )
                    if key
                    in ("counts", "ordinals", "offsets", "order", "gate", "total")
                }
                mod._schedule(storage, ids.flatten(), e, rows, rows, stream)
                keep[rows] = storage
            storage = keep[rows]
            order, tiles, total = storage["order"], storage["gate"], storage["total"]

        def run(config=config, order=order, tiles=tiles, total=total):
            for bank in banks:
                operands = (
                    x if len(config) == 7 and config[6] >> 64 & 1 else codes,
                    sx,
                    bank[p],
                    bank[p + 2],
                    bank[p + 4],
                    order,
                    tiles,
                    total,
                    weights,
                    wide if gate and len(config) == 7 and config[5] & 32 else out,
                    n,
                    k,
                    top,
                    activation,
                    config,
                )
                current = mod.fx.Stream(torch.cuda.current_stream())
                if config[0] < 16:
                    mod._launch_dot_impl(*operands, e, direct, current)
                elif len(config) == 7:
                    mod._launch_panel_impl(*operands, current)
                elif len(config) == 6:
                    mod._launch_coop_impl(*operands, current)
                else:
                    mod._launch_wave_impl(*operands, current)

        graphs[config] = capture(run)
    samples = measure(
        graphs, args.rounds, target_us=args.time_us, copies=len(banks), warmup_us=3000
    )
    best = min(samples, key=lambda a: statistics.median(samples[a]))
    usec = statistics.median(samples[best])
    mem = sum(c > 0 for c in counts) * n * k * (2 if gate else 1) * 9 / 16 / 631880
    math_us = 2 * r * n * k * (2 if gate else 1) / 225100000
    print(
        model,
        m,
        ("gate" if gate else "down"),
        len(layouts),
        best,
        round(usec, 2),
        round(100 * max(mem, math_us) / usec, 1),
        flush=True,
    )
    append(
        args.out,
        {
            "model": model,
            "m": m,
            "stage": ("gate" if gate else "down"),
            "seed": seed,
            "copies": len(banks),
            "active": sum(c > 0 for c in counts),
            "runs": [
                {"config": list(config), "us": us} for config, us in samples.items()
            ],
        },
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("kind")
    parser.add_argument("out", type=Path)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--time-us", type=int, default=1500)
    parser.add_argument("--models", nargs="+", default=list(SHAPES))
    parser.add_argument("--ms", type=int, nargs="+")
    args = parser.parse_args()
    mod = load(args.source)
    append(
        args.out,
        {
            "device": device(),
            "source": digest(args.source),
            "kind": args.kind,
            "rounds": args.rounds,
            "time_us": args.time_us,
        },
    )
    for model in args.models:
        h, i, _e, _top = SHAPES[model]
        for m in args.ms or (
            [1, 2, 4, 8, 16, 32]
            if args.kind == "direct"
            else [8, 16, 32, 64, 128, 256, 512]
        ):
            case = inputs(model, m)
            for gate in [True, False]:
                k = h if gate else i
                if args.kind in ("direct", "dots"):
                    layouts = list(dots(k, gate, args.kind == "dots"))
                elif args.kind == "split":
                    layouts = [
                        (bm, mode, False, split)
                        for bm in (16, 32, 48, 64)
                        for mode in (10, 20, 30)
                        for split in (2, 4, 8)
                        if bm * split <= 256
                        and split <= k // 64
                        and (bm <= 32 or split <= 2)
                    ]
                elif args.kind == "coop":
                    layouts = [
                        (gm * waves, bn, bk, gm, gn, mode)
                        for gm, gn in (
                            [(16, 16), (32, 16), (48, 16), (64, 16)]
                            if gate
                            else [(32, 16), (32, 32), (48, 16), (64, 16)]
                        )
                        for waves in (2, 4)
                        for bn in (32, 64)
                        for bk in (64, 128)
                        for mode in (0, 2, 1)
                        if k % bk == 0
                        and gm * waves <= 160
                        and 2 <= waves * bn // gn <= 8
                        and (bk == 64 or mode == 0)
                        and (mode != 1 or gm <= 32)
                        and gm * waves * (bk + 16)
                        + bn
                        * (2 if gate else 1)
                        * (bk // 2 * (2 if mode == 2 else 1) + 16)
                        < 65536
                    ]
                elif args.kind == "wave":
                    layouts = [
                        (bm, step, False)
                        for bm in (16, 32, 48, 64, 80, 96)
                        for step in (1, 2, 4, 10, 20, 30)
                        if bm <= 64 or not gate
                    ]
                else:
                    raise ValueError(args.kind)
                projection(mod, args, model, m, case, gate, layouts)
            del case


if __name__ == "__main__":
    main()
