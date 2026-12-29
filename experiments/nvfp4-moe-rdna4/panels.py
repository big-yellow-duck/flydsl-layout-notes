"""Explore decode location, shared storage, CTA tiles and wave shapes for prefill."""

import argparse
from pathlib import Path

import torch
from common import SHAPES, append, device, digest, inputs, load
from screen import projection
from tune import rows


def valid(gate, n, k, layout):
    bm, bn, bk, gm, gn, flags, unroll = layout
    if any((bm % gm, bn % gn, k % bk)):
        return False
    paired = gate and not flags & 32
    if n * (2 if gate and flags & 32 else 1) % bn:
        return False
    stages = 2 if flags & 16 else 1
    if unroll % stages:
        return False
    width = bn * (2 if paired else 1)
    waves = (bm // gm) * (bn // gn)
    pad = 0 if flags & 4 else 8
    stored = bk // 2 if flags & 1 else bk
    scales = width * (bk // 16) if flags & 2 else 0
    lds = stages * (bm * (bk + pad) + width * (stored + pad) + scales)
    return (
        2 <= waves <= 16
        and lds <= 65536
        and gm * gn * (2 if paired else 1) <= 3072
        and bm * (bk // 16) <= waves * 32 * 12
        and width * (bk // 32) <= waves * 32 * 8
    )


def proposals(kind, gate, n, k):
    # Gate tile widths below always include both halves of the projection.
    def layout(bm, bn, bk, gm, gn, flags, unroll=1):
        halves = 2 if gate and not flags & 32 else 1
        return bm, bn // halves, bk, gm, gn // halves, flags, unroll

    if kind == "issue":
        for bm, bn, gm, gn in [
            (32, 64, 16, 32),
            (32, 128, 16, 32),
            (48, 128, 16, 32),
            (64, 64, 16, 32),
            (64, 64, 32, 32),
            (64, 128, 32, 32),
            (64, 128, 64, 32),
            (96, 64, 48, 32),
            (96, 128, 48, 32),
            (128, 64, 32, 32),
            (128, 64, 64, 32),
            (128, 128, 32, 32),
            (128, 128, 64, 32),
            (192, 128, 48, 32),
            (192, 128, 64, 32),
            (64, 64, 32, 16),
            (96, 64, 48, 16),
            (128, 64, 64, 16),
        ]:
            if gate and gn == 16:
                continue
            for bk in (64, 128):
                for flags in [516, 772, 768] if gate else [260, 772]:
                    cfg = layout(bm, bn, bk, gm, gn, flags)
                    if valid(gate, n, k, cfg):
                        yield cfg
    elif kind == "geometry":
        for bm in (32, 48, 64, 80, 96, 112, 128, 144, 160, 192, 256):
            for bn in (64, 128):
                for gm in (16, 32, 48, 64, 80, 96):
                    if bm % gm or bm // gm > 4 or (gm >= 80 and bm != gm):
                        continue
                    for gn in (32, 64) if gate else (16, 32, 64):
                        if gn == 64 and gm > 32:
                            continue
                        for bk in (64, 128):
                            cfg = layout(bm, bn, bk, gm, gn, 4)
                            if valid(gate, n, k, cfg):
                                yield cfg
    elif kind in ("core", "separate"):
        for bm, bn, gm, gn in [
            (32, 64, 16, 32),
            (32, 128, 16, 32),
            (32, 128, 32, 32),
            (48, 64, 16, 32),
            (48, 128, 16, 32),
            (48, 128, 48, 32),
            (64, 64, 16, 32),
            (64, 64, 32, 32),
            (64, 128, 32, 32),
            (64, 128, 64, 32),
            (64, 128, 16, 32),
            (64, 128, 32, 64),
            (80, 128, 80, 32),
            (96, 64, 48, 32),
            (96, 128, 48, 32),
            (96, 128, 32, 32),
            (96, 128, 96, 32),
            (128, 64, 32, 32),
            (128, 64, 64, 32),
            (128, 128, 32, 32),
            (128, 128, 64, 32),
            (128, 128, 32, 64),
            (160, 128, 80, 32),
            (192, 64, 48, 32),
            (192, 128, 96, 32),
            (192, 128, 48, 32),
            (192, 128, 64, 32),
            (256, 128, 64, 32),
            (32, 64, 32, 16),
            (64, 64, 32, 16),
            (64, 128, 32, 16),
            (64, 64, 64, 16),
            (96, 64, 48, 16),
            (128, 64, 32, 16),
            (128, 64, 64, 16),
            (128, 128, 64, 16),
            (128, 64, 128, 16),
            (192, 64, 96, 16),
        ]:
            if gate and gn == 16 and kind != "separate":
                continue
            for bk in (64, 128):
                if bk == 128 and bm <= 48 and bn <= 64:
                    continue
                flags = 36 if kind == "separate" else 4
                cfg = layout(bm, bn, bk, gm, gn, flags)
                if valid(gate, n, k, cfg):
                    yield cfg
    elif kind == "pipeline":
        for bm, bn, gm, gn in [
            (64, 64, 16, 32),
            (64, 64, 32, 32),
            (64, 128, 32, 32),
            (96, 128, 48, 32),
            (128, 64, 64, 32),
            (128, 128, 64, 32),
            (128, 128, 32, 32),
            (128, 64, 64, 16),
            (128, 128, 64, 16),
        ]:
            if gate and gn == 16:
                continue
            for bk in (64, 128):
                for flags, unroll in [
                    (0, 1),
                    (1, 1),
                    (5, 1),
                    (4, 1),
                    (6, 1),
                    (7, 1),
                    (132, 1),
                    (4, 2),
                    (20, 2),
                    (21, 2),
                    (22, 2),
                    (148, 2),
                ]:
                    cfg = layout(bm, bn, bk, gm, gn, flags, unroll)
                    if valid(gate, n, k, cfg):
                        yield cfg
    else:
        raise ValueError(kind)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument(
        "kind", choices=["core", "separate", "geometry", "pipeline", "issue"]
    )
    parser.add_argument("out", type=Path)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--time-us", type=int, default=1900)
    parser.add_argument("--models", nargs="+", default=list(SHAPES))
    parser.add_argument(
        "--ms", type=int, nargs="+", default=[512, 1024, 2048, 4096, 8192]
    )
    args = parser.parse_args()
    mod = load(args.source)
    header = {
        "device": device(),
        "kind": args.kind,
        "source": digest(args.source),
        "driver": digest(__file__),
        "rounds": args.rounds,
        "time_us": args.time_us,
    }
    metadata = args.out.with_name(f"{args.kind}-isa.jsonl")
    excluded = set()
    if metadata.exists():
        records = rows(metadata)
        assert next(records)["source"] == header["source"]
        # A spilled tile can run over an order of magnitude slower.
        for r in records:
            if (
                r["private_segment_fixed_size"]
                or r["vgpr_spill_count"]
                or r["sgpr_spill_count"]
            ):
                excluded.add((r["model"], r["stage"], tuple(r["config"])))
        header["isa"] = digest(metadata)
    done = set()
    if args.out.is_file():
        data = rows(args.out)
        assert next(data) == header
        done = {(r["model"], r["m"], r["stage"]) for r in data}
    else:
        append(args.out, header)
    for model in args.models:
        h, i, _e, _top = SHAPES[model]
        for m in args.ms:
            active = [
                gate
                for gate in ([True] if args.kind == "separate" else [True, False])
                if (model, m, ("gate" if gate else "down")) not in done
            ]
            if not active:
                continue
            case = inputs(model, m)
            for gate in active:
                n, k = (i, h) if gate else (h, i)
                options = list(dict.fromkeys(proposals(args.kind, gate, n, k)))
                stage = "gate" if gate else "down"
                allowed = [c for c in options if (model, stage, c) not in excluded]
                projection(mod, args, model, m, case, gate, allowed)
            del case


if __name__ == "__main__":
    main()
