"""Evaluate an independent block shape for a narrow second output.

Compile first. Discard duplicate machine code, excess LDS, private storage
and scratch before device testing. The baseline and the two single-operation
plans remain controls. Trials can only nominate a challenger.
"""

from collections import Counter, defaultdict
from contextlib import nullcontext
from unittest.mock import patch
from pathlib import Path
import argparse, csv, json, sys

from pair_wide import RUNS, load, dump, packed, freeze
from plans import rows


def main_candidates():
    pool = defaultdict(list)
    for r in rows(["p0", "p0large", "addons", "pipe", "oblong", "cross"]):
        if r["m"] < 16 or r["m"] > 512 or r["id"] not in (109, 110, 118, 119):
            continue
        key = r["m"], r["n"]
        for v in r["results"]:
            cfg = v["spec"]
            if not isinstance(cfg, dict) or cfg["kernel"] not in (
                "stage_a",
                "prefetch",
                "pipeline",
            ):
                continue
            if cfg["kernel"] != "stage_a":
                if cfg.get("schedule", 0) > 2 or cfg.get("direct", 0):
                    continue
                cfg = {
                    k: cfg[k]
                    for k in (
                        "group_tile_m",
                        "group_tile_n",
                        "waves_m",
                        "waves_n",
                        "stage_k",
                        "right_cache_modifier",
                        "pad",
                        "rotate",
                        "schedule",
                        "stages",
                    )
                    if k in cfg
                }
                cfg.update(kernel="pair_prefetch", group_m=4)
            pool[key].append((v["us"], cfg))
    for m, n in list(pool):
        for bm, bn, bk, w, rot, sch, st, cc in [
            (32, 64, 64, 2, 1, 0, 1, 6),
            (64, 128, 64, 4, 1, 0, 1, 6),
            (128, 64, 64, 4, 1, 0, 1, 6),
            (64, 128, 64, 4, 1, 2, 2, 0),
            (64, 64, 64, 4, 0, 2, 2, 0),
            (64, 128, 32, 8, 1, 2, 2, 0),
        ]:
            if bm <= m:
                cfg = dict(
                    kernel="stage_a",
                    tile_m=bm,
                    tile_n=bn,
                    stage_k=bk,
                    waves=w,
                    rotate=rot,
                    stages=st,
                    schedule=sch,
                    cache=cc,
                    store_cache=3 if st == 2 else 0,
                )
                pool[m, n].append((1e8, cfg))
    return pool


def candidates(base, prepare, pool):
    for key in load(base + "_search"):
        m, n, a, k, s, t = shape = tuple(map(int, key.split("/")[1:]))
        if not 16 <= m <= 512:
            continue
        grid = {}
        used = Counter()
        seen = set()
        for us, c in sorted(pool[m, n], key=lambda v: v[0]):
            staged = c["kernel"] == "stage_a"
            bm, bn, w = (
                (c["tile_m"], c["tile_n"], c["waves"])
                if staged
                else (c["group_tile_m"], c["group_tile_n"], c["waves_m"] * c["waves_n"])
            )
            if m % bm or n % bn or w not in (2, 4, 8):
                continue
            if used[staged] >= 5 or packed(c) in seen:
                continue
            seen.add(packed(c))
            used[staged] += 1

            def add(config, orders):
                for order in orders:
                    v = dict(config=config, order=order)
                    try:
                        plan = prepare(shape, v)
                    except ValueError:
                        continue
                    grid.setdefault(plan, v)

            if a % bn:
                add(dict(c, uniform_tail=1), [1, 0, 2])
            for j, (tm, tn, bk, shift) in enumerate(
                (
                    (16, 32, 256, 1),
                    (32, 32, 512 if w >= 4 else 256, 0),
                    (16, 16, 128 * w, 1),
                    (32, 64, 256, 1),
                )
            ):
                if m % tm or a % tn or used[staged] > 2 and j > 1:
                    continue
                local = dict(
                    kernel="local_k",
                    group_tile_m=tm,
                    group_tile_n=tn,
                    stage_k=bk,
                    waves_k=w,
                    distributed=1,
                    contiguous=1,
                    shift=shift,
                    right_cache_modifier=6,
                )
                add(dict(c, auxiliary=local), [1, 0, 2] if j == 0 else [1, 0])
        # The R9700 screen exposed this shape with a deeper K reduction on
        # the narrow branch. Test it on RDNA 3.5 using the padded weight pitch.
        if m >= 128:
            for bk, rotation, sch, cache in [
                (64, 1, 1, 0),
                (64, 3, 1, 0),
                (64, 0, 1, 0),
                (64, 1, 1, 6),
                (32, 1, 2, 0),
            ]:
                for b_m, b_n, b_k, shift in [
                    (32, 32, 1024, 0),
                    (32, 32, 1024, 1),
                    (16, 32, 512, 1),
                ]:
                    local = dict(
                        kernel="local_k",
                        group_tile_m=b_m,
                        group_tile_n=b_n,
                        stage_k=b_k,
                        waves_k=8,
                        distributed=1,
                        contiguous=1,
                        shift=shift,
                        right_cache_modifier=0,
                    )
                    cfg = dict(
                        kernel="pair_prefetch",
                        group_tile_m=128,
                        group_tile_n=128,
                        stage_k=bk,
                        waves_m=4,
                        waves_n=2,
                        group_m=m // 128,
                        stages=2,
                        schedule=sch,
                        pad=-1,
                        rotate=rotation,
                        right_cache_modifier=cache,
                        auxiliary=local,
                    )
                    for order in [1, 0, 2] if base == "dual" else [1, 0]:
                        item = {"config": cfg, "order": order}
                        try:
                            plan = prepare(shape, item)
                        except ValueError:
                            continue
                        grid.setdefault(plan, item)
        if grid:
            yield key, shape, grid


def compile_base(base, prepare, pool):
    import torch
    import flydsl.expr as fx
    from isa import inspect_code

    result = {}
    pilot = {}
    counters = Counter()
    with (RUNS / f"{base}_tail_isa.csv").open("w") as f:
        writer = None
        for key, shape, grid in candidates(base, prepare, pool):
            m, n, aux, k, s, _ = shape
            x = torch.empty((m, k), dtype=torch.bfloat16)
            ts = (
                x,
                x.new_empty((n, s))[:, :k],
                x.new_empty((m, n)),
                x.new_empty((aux, s))[:, :k],
                x.new_empty((m, aux)),
            )
            seen = set()
            options = []
            small = {}
            for plan, v in grid.items():
                obj = plan.compile(ts, fx.Stream(None), compile_only=True)
                stats = inspect_code(obj)
                is_bad = (
                    any(
                        stats[n]
                        for n in (
                            "scratch",
                            "vgpr_spill_count",
                            "sgpr_spill_count",
                            "private_segment_fixed_size",
                        )
                    )
                    or stats["group_segment_fixed_size"] > 65536
                )
                assert stats["wmma"] and stats["wavefront_size"] == 32
                decision = (
                    "scratch"
                    if is_bad
                    else "duplicate"
                    if stats["digest"] in seen
                    else "test"
                )
                row = dict(key=key, spec=packed(v), decision=decision, **stats)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                counters[decision] += 1
                if decision == "test":
                    options.append(v)
                    seen.add(stats["digest"])
                    small.setdefault(
                        (v["config"]["kernel"], "auxiliary" in v["config"], v["order"]),
                        v,
                    )
            if options:
                result[key] = options
                if m in (32, 128, 512):
                    pilot[key] = list(small.values())
            print(key, len(grid), len(options), counters, flush=True)
    dump(RUNS / f"{base}_tail_grid.json", result)
    dump(RUNS / f"{base}_tail_sample.json", pilot)


def compile_all():
    import torch
    from lab1201.tail.rdna_linear.paired import prepare

    pool = main_candidates()
    with (
        torch.inference_mode(),
        patch.object(torch.cuda, "device", side_effect=nullcontext),
        patch.object(torch.cuda, "current_stream", return_value=None),
    ):
        for base in ("dual", "qsa"):
            compile_base(base, prepare, pool)


def challenge(base):
    options = freeze([RUNS / (base + "_tail_scan.jsonl")], keep=3)
    assert options.keys() == load(base + "_tail_grid").keys()
    prior = load(base + "_pre_tail")
    for key, values in options.items():
        values.extend(prior[key])
        assert len(set(map(packed, values))) == len(values)
    dump(RUNS / (base + "_tail_short.json"), options)


def merge(base):
    results = freeze([RUNS / (base + "_tail_rerun.jsonl")])
    assert results.keys() == load(base + "_tail_short").keys()
    prior = load(base + "_pre_tail")
    print(
        "Changes",
        Counter(v[0]["config"]["kernel"] for k, v in results.items() if prior[k] != v),
    )
    prior.update(results)
    dump(RUNS / (base + "_tail_final.json"), prior)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["compile", "challenge", "merge"])
    p.add_argument("base", nargs="?", choices=["dual", "qsa"])
    a = p.parse_args()
    if a.action == "compile":
        compile_all()
    else:
        globals()[a.action](a.base)
