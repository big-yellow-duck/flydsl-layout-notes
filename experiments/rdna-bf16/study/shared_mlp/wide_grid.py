"""Screen WMMA schedules for larger Qwen4 shared-expert projections."""

from argparse import ArgumentParser
from contextlib import nullcontext
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
from random import Random
from unittest.mock import patch

from hc_gated.review import packed, save
from .grid import geometry


def pilot(m, up, width):
    from .wide import Matrix

    # M tails exercise finite AMD buffers. Include at least one unsplit wave
    # and a 2 by 2 epilogue divided across a full four-wave group.
    for bm, bn, wk, u, c, order in [
        (16, 16, 4, 4, 0, 0),
        (16, 16, 8, 2, 1, 0),
        (16, 16, 2, 4, 0, 0),
        (16, 32, 4, 2, 1, 2),
        (32, 16, 4, 4, 0, 0),
        (32, 32, 1, 2, 1, 0),
        (32, 16, 1, 4, 1, 0),
        (32, 32, 4, 2, 0, 0),
        (64, 16, 1, 2, 0, 0),
        (16, 32, 2, 4, 1, 0),
        (16, 16, 1, 4, 1, 0),
    ]:
        if m < bm and m <= bm // 2:
            continue
        if wk >= 8 and m >= 256:
            continue
        if m >= 128 and (bm, bn) == (16, 16) and wk >= 4:
            continue
        yield Matrix(
            bm=bm,
            bn=bn,
            waves_k=wk,
            unroll=min(u, (2048 if up else width) // (16 * wk)),
            cache=c,
            gate_rows=min(4, wk) if up else 1,
            contiguous=(wk >= 4) * 1,
            order=order,
        )


def schedules(m, up, width, budget):
    from .wide import Matrix, parameters

    yield from pilot(m, up, width)
    rng = Random(279379 + m * 17 + width * 3 + up)
    count = 0
    seen = set()
    while count < budget:
        bm = rng.choice([b for b in (16, 32, 64) if b <= max(16, m)])
        bn = rng.choice((16, 32, 64))
        wk = rng.choice((1, 1, 2, 4, 8) if m < 128 else (1, 1, 1, 2, 4))
        unroll = rng.choice((1, 2, 4, 4, 8))
        c = Matrix(
            bm,
            bn,
            wk,
            unroll,
            rng.randrange(2),
            rng.choice((0, 1, 3, 6)),
            0,
            rng.choice((0, 3)),
            rng.randrange(2),
            rng.choice((0, 0, 0, 1, 3)),
            rng.choice((1, 2, 4)) if up else 1,
            rng.choice((0, 1, 2)) if up else rng.choice((0, 2)),
        )
        if c in seen:
            continue
        try:
            parameters(m, up, c, width)
        except ValueError:
            continue
        seen.add(c)
        count += 1
        yield c


def inspect(args, *, ordered=False):
    import torch
    import flydsl.expr as fx
    from lab1151.isa import inspect_code

    if ordered:
        from .ordered import Ordered as Matrix, parameters, compile_tile
        from .ordered_grid import schedules as candidates
    else:
        from .wide import Matrix, parameters, compile_tile

        candidates = schedules

    assert os.environ["FLYDSL_GPU_ARCH"] == args.arch
    width = 512 // args.tp
    pitch = 2048 if args.arch == "gfx1201" else 2112
    selected = {}
    keys = [(m, stage) for m in args.ms for stage in ("up", "down")]
    plan = json.loads(args.plan.read_bytes()) if args.plan else None
    if plan:
        keys = []
        for key in plan:
            isa, ms, stage = key.split("/")
            assert isa == args.arch and stage in ("up", "down")
            keys.append((int(ms), stage))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with (
        torch.inference_mode(),
        patch.object(torch.cuda, "device", side_effect=nullcontext),
        patch.object(torch.cuda, "current_stream", return_value=None),
        args.out.with_suffix(".isa.jsonl").open("x") as f,
    ):
        for m, stage in keys:
            key = f"{args.arch}/{m}/{stage}"
            up = stage == "up"
            ts = geometry(m, pitch, up, width)
            seen = set()
            choices = []
            choices_seen = set()
            configs = (
                [Matrix(**d) for d in plan[key]]
                if plan
                else candidates(m, up, width, args.extra)
            )
            for c in configs:
                if ordered and up and args.arch == "gfx1151":
                    c = replace(c, k_chunk=16)
                if packed(asdict(c)) in choices_seen:
                    continue
                choices_seen.add(packed(asdict(c)))
                stats = []
                for compiled in (False, True) if up and args.both else (up,):
                    p = parameters(m, up, c, width, fused_activation=compiled)
                    obj = compile_tile(up, ts, p, fx.Stream(None))
                    d = inspect_code(obj)
                    assert d["wavefront_size"] == 32
                    if ordered:
                        assert d["dot"] and not d["wmma"]
                    else:
                        assert d["wmma"] and (not up or d["dot"])
                    stats.append(dict(compiled=compiled, **d))
                binary = tuple(d["digest"] for d in stats)
                spills = any(
                    d[n]
                    for d in stats
                    for n in (
                        "scratch",
                        "private_segment_fixed_size",
                        "sgpr_spill_count",
                        "vgpr_spill_count",
                    )
                )
                keep = not spills and binary not in seen
                if keep:
                    choices.append(asdict(c))
                    seen.add(binary)
                print(
                    json.dumps(
                        dict(
                            key=key,
                            tp=args.tp,
                            config=asdict(c),
                            accepted=keep,
                            spills=spills,
                            objects=stats,
                        )
                    ),
                    file=f,
                    flush=True,
                )
            assert choices, key
            selected[key] = choices
            print(key, len(choices), len(choices_seen), flush=True)
        save(args.out, selected)


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--arch", required=True, choices=("gfx1151", "gfx1100", "gfx1201"))
    ap.add_argument("--tp", type=int, required=True, choices=(1, 2))
    ap.add_argument("--ms", nargs="+", type=int, default=[16, 24, 64, 128, 512])
    ap.add_argument("--extra", type=int, default=0)
    ap.add_argument("--plan", type=Path)
    ap.add_argument("--both", action="store_true")
    inspect(ap.parse_args())
