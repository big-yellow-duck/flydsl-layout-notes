"""Compile and check paired WMMA schedules offline before any graph qualification."""

import argparse
import json
import os
from contextlib import nullcontext
from dataclasses import asdict
from itertools import product
from pathlib import Path
from unittest.mock import patch


def candidates(up):
    from shared_mlp import gate4, wide

    if up:
        for pair, u, cache in product((1, 2, 0), (4, 8, 2, 16), (0, 6)):
            yield asdict(gate4.Schedule(unroll=u, cache=cache, pair=pair))
        for u, barrier, cache in product((4, 8, 16), (1, 2), (0, 6)):
            yield asdict(gate4.Schedule(unroll=u, cache=cache, barrier=barrier))
        for u, first, scalar in product((4, 8), (0, 1), (2, 4)):
            yield asdict(
                gate4.Schedule(unroll=u, store=0, first=first, scalar_unroll=scalar)
            )
    else:
        for unroll, cache, order in product((2, 4, 8), (0, 6), (0, 2)):
            yield asdict(
                wide.Matrix(waves_k=1, cache=cache, unroll=unroll, order=order)
            )
        for bn, unroll, cache in product((16, 32), (2, 4, 8), (0, 6)):
            yield asdict(
                wide.Matrix(waves_k=1, bn=bn, cache=cache, unroll=unroll, store=0)
            )


def check(m, mid, up, c):
    import flydsl.expr as fx
    from lab1151.isa import inspect_code
    from shared_mlp import gate4, wide
    from shared_mlp.grid import geometry

    ts = geometry(m, 2112, up, mid)
    if up:
        for act in (False, True):
            p = gate4.parameters(m, mid, gate4.Schedule(**c), fused_activation=act)
            yield inspect_code(gate4.compile_tile(ts, p, fx.Stream(None)))
    else:
        p = gate4.down_parameters(m, mid, wide.Matrix(**c))
        yield inspect_code(wide.compile_tile(False, ts, p, fx.Stream(None)))


def clean(s):
    assert s["wavefront_size"] == 32 and s["wmma"] > 0
    return not any(
        s[k]
        for k in (
            "scratch",
            "private_segment_fixed_size",
            "sgpr_spill_count",
            "vgpr_spill_count",
        )
    )


def make(path, keys, source):
    import torch

    assert (
        os.environ["ROCR_VISIBLE_DEVICES"] == ""
        and os.environ["FLYDSL_GPU_ARCH"] == "gfx1151"
    )
    study = json.loads(source.read_bytes()) if source else {}
    result = {}
    path.parent.mkdir(parents=True, exist_ok=True)
    assert not path.exists()
    with (
        patch.object(torch.cuda, "device", side_effect=nullcontext),
        patch.object(torch.cuda, "current_stream", return_value=None),
        path.with_suffix(".isa.jsonl").open("x") as f,
    ):
        for key in sorted(study or keys):
            m, tp = map(int, key.split("/"))
            assert m in (6, 7, 8, 16) and tp in (1, 2)
            mid = 512 // tp
            checked = {}
            for up in (True, False):
                stage = "up" if up else "down"
                blocks = (
                    [s[stage] for s in study[key]] if study else list(candidates(up))
                )
                selected = []
                seen = set()
                for c in blocks:
                    if c in selected:
                        continue
                    metrics = list(check(m, mid, up, c))
                    ids = tuple(v["digest"] for v in metrics)
                    valid = all(clean(v) for v in metrics)
                    chosen = valid and ids not in seen
                    if chosen:
                        selected.append(c)
                        seen.add(ids)
                    row = {
                        "key": key,
                        "stage": stage,
                        "spec": c,
                        "stats": metrics,
                        "valid": valid,
                        "fresh": chosen,
                    }
                    print(json.dumps(row), file=f, flush=True)
                assert selected
                checked[stage] = selected
                print(key, stage, len(selected), "/", len(blocks), flush=True)
            if study:
                result[key] = [
                    p
                    for p in study[key]
                    if all(p[k] in checked[k] for k in ("up", "down"))
                ]
            else:
                # Vary one stage while holding the other constant in the full projection.
                u, d = checked["up"], checked["down"]
                result[key] = [{"up": s, "down": d[0]} for s in u] + [
                    {"up": u[0], "down": s} for s in d[1:]
                ]
            assert result[key]
    path.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--keys", nargs="+", default=["8/1", "8/2", "16/1", "16/2"])
    ap.add_argument("--from-plan", type=Path)
    args = ap.parse_args()
    make(args.output, args.keys, args.from_plan)
