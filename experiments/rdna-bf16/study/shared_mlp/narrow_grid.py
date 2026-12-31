"""Compile short-K shared down candidates without occupying the GPU."""

import argparse, json, os, random
from contextlib import nullcontext
from dataclasses import asdict
from itertools import product
from pathlib import Path
from unittest.mock import patch
import torch
import flydsl.expr as fx
from lab1151.isa import inspect_code
from .packed import Packed, parameters, compile_tile
from .grid import geometry


def candidates(m, k, seed):
    rng = random.Random(seed + 11 * m + k)
    for lanes, cols in product((8, 16, 32, 4), (1, 2, 4, 8)):
        if (
            m * cols > 32
            or k * cols > 8 * lanes * 16
            or (lanes == 32 and cols == 1 and k == 256)
        ):
            continue
        for j in range(8):
            yield Packed(
                lanes=lanes,
                waves=(1, 2, 4, 8)[j % 4],
                cols=cols,
                chains=(1 if j < 4 else rng.choice((1, 2, 4))),
                cache=([6, 0, 3, 6][j] if j < 4 else rng.choice((0, 1, 3, 6))),
                reduction=1 if j < 4 else rng.choice((0, 1, 2)),
                store=0 if j < 2 else rng.choice((0, 3, 6)),
                rotate=int(8 * lanes < k and (j == 3 or j > 4 and rng.random() < 0.5)),
                prefetch=int(j == 2 or j >= 4 and rng.random() < 0.5),
            )


def generate(args):
    assert os.environ.get("FLYDSL_GPU_ARCH") == args.arch
    k = 512 // args.tp
    plans = {}
    with (
        torch.inference_mode(),
        patch.object(torch.cuda, "device", side_effect=nullcontext),
        patch.object(torch.cuda, "current_stream", return_value=None),
        args.out.with_suffix(".isa.jsonl").open("x") as f,
    ):
        for m in args.ms:
            key = f"{args.arch}/{m}/down"
            ts = geometry(m, 2048, False, k)
            specs = []
            seen = set()
            for c in candidates(m, k, args.seed):
                p = parameters(m, k, c)
                v = inspect_code(compile_tile(ts, p, fx.Stream(None)))
                assert v["wavefront_size"] == 32 and v["dot"] > 0
                ok = (
                    not any(
                        v[name]
                        for name in (
                            "private_segment_fixed_size",
                            "sgpr_spill_count",
                            "vgpr_spill_count",
                            "scratch",
                        )
                    )
                    and v["digest"] not in seen
                )
                seen.add(v["digest"])
                if ok:
                    specs.append(asdict(c))
                print(
                    json.dumps(dict(key=key, config=asdict(c), accepted=ok, **v)),
                    file=f,
                    flush=True,
                )
            print(key, len(specs), len(seen), flush=True)
            assert specs
            plans[key] = specs
    args.out.write_text(json.dumps(plans, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--arch", required=True)
    p.add_argument("--tp", type=int, choices=(1, 2), required=True)
    p.add_argument("--seed", type=int, default=963117)
    p.add_argument("--ms", type=int, nargs="+", default=list(range(1, 9)))
    generate(p.parse_args())
