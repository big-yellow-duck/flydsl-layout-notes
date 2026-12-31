"""Prove exact tile ownership of grouped and interleaved strip traversals."""

import argparse
import json
import os
from collections import Counter
from itertools import product
from statistics import median

from hc_gated.dot_lab.subwave_report import gain

from .grid import ROOT, read, records, route, save
from .report import load

WIDTHS = (128, 256)


def origin(spec):
    assert spec["kernel"] == "visit_strip"
    return {
        **{k: v for k, v in spec.items() if k not in ("group_rows", "order")},
        "kernel": "strip_down",
    }


def pool(m):
    key = route(m)
    choices = [read(tag + "_hold")[key]["candidate"] for tag in ("width", "short")]
    assert choices[0] != choices[1]
    for base in choices:
        rows = m // base["group_tile_m"]
        for order in (0, 1, 2):
            for g in (1,) if order == 2 else (1, 2, 4):
                if g >= rows:
                    continue
                yield {**base, "kernel": "visit_strip", "order": order, "group_rows": g}


def layout(m, s):
    bm, bn, g, order, first = (
        s[k] for k in ("group_tile_m", "group_tile_n", "group_rows", "order", "first")
    )
    rows = m // bm
    nt = 256 // bn
    tiles = []
    for gid in range(rows * (nt + 1)):
        if order == 0:
            if gid < rows if first else gid >= nt * rows:
                row, col = gid % rows, nt
            else:
                index = gid - first * rows
                row = index // (g * nt) * g + index % g
                col = index // g % nt
        else:
            if order == 1:
                row = gid // (g * (nt + 1)) * g + gid % g
                slot = gid // g % (nt + 1)
            else:
                row = gid % rows
                slot = (gid // rows + row) % (nt + 1)
            col = (slot - first) % (nt + 1)
        address = row + (16 if col == nt else col) * rows
        tiles.append((row, col, address))
    target = [
        (r, c, r + (16 if c == nt else c) * rows)
        for r, c in product(range(rows), range(nt + 1))
    ]
    assert Counter(tiles) == Counter(target)
    return tuple(t[2] for t in tiles)


def inspect():
    import subprocess
    from contextlib import nullcontext
    from unittest.mock import patch

    import flydsl.compiler as flyc
    import torch

    from lab1151 import isa

    from . import strip_down, visit_strip
    from .isa import coverage
    from .traffic_walk import parse

    assert (
        os.environ["ROCR_VISIBLE_DEVICES"] == ""
        and os.environ["FLYDSL_GPU_ARCH"] == "gfx1151"
    )

    def record(*a, **k):
        binary = isa.build(*a, **k)
        info = isa.inspect_code(binary)
        asm = subprocess.check_output(
            [isa.LLVM / "llvm-objdump", "-d", "-"], input=binary.binaries()["kernels"]
        ).decode()
        assert parse(asm)[1] == info["digest"]
        (ROOT / ("visit_" + info["digest"][:16] + ".asm")).write_text(asm)

        def launch(*args):
            isa.calls.append(info)

        return launch

    rows = []
    plan = {}
    with (
        patch.object(torch.cuda, "current_stream", return_value=None),
        patch.object(torch.cuda, "device", side_effect=nullcontext),
        patch.object(flyc, "compile", side_effect=record),
        torch.inference_mode(),
    ):
        for m in WIDTHS:
            a = torch.empty((m, 8192), dtype=torch.bfloat16)
            b = torch.empty((272, 8256), dtype=a.dtype)[:, :8192]
            observed = set()
            keep = []
            for spec in pool(m):
                address = layout(m, spec)
                marker = (json.dumps(origin(spec), sort_keys=True), address)
                assert marker not in observed
                observed.add(marker)
                cfg = visit_strip.VisitConfig(
                    **{k: v for k, v in spec.items() if k != "kernel"}
                )
                ref = strip_down.Config(
                    **{k: v for k, v in origin(spec).items() if k != "kernel"}
                )
                isa.calls.clear()
                with patch.object(
                    visit_strip, "projection_shape", return_value=(m, 272, 8192)
                ):
                    output = visit_strip.matmul_visit(a, b, cfg)
                assert output.shape == (m, 272)
                (obj,) = isa.calls
                spills = any(
                    obj[k]
                    for k in (
                        "scratch",
                        "private_segment_fixed_size",
                        "sgpr_spill_count",
                        "vgpr_spill_count",
                    )
                )
                assert (
                    obj["wavefront_size"] == 32
                    and obj["group_segment_fixed_size"]
                    == cfg.group_tile_m * cfg.group_tile_n * cfg.waves_k * 4
                )
                rows.append(
                    {"m": m, **spec, **obj, **coverage(m, ref), "spills": int(spills)}
                )
                if not spills:
                    keep.append(spec)
            originals = [
                read(tag + "_hold")[route(m)]["candidate"] for tag in ("width", "short")
            ]
            assert all(any(origin(s) == base for s in keep) for base in originals)
            plan[route(m)] = {
                "current": read("width_hold")[route(m)]["current"],
                "origins": originals,
                "choices": keep,
            }
            print(m, len(keep), "/", len(observed), flush=True)
    records("visit_strip_isa", rows)
    save("visit_grid", plan)


def choose():
    plans = read("visit_grid")
    rows = []
    winners = {}
    for key, r in load("visit").items():
        s = r["times"]["rotate"]
        p = plans[key]
        assert r["specs"] == [
            "stock",
            "stock",
            p["current"],
            *p["origins"],
            *p["choices"],
        ]
        assert (
            r["clock"] == "hip_event" and r["copies"] == 80 and len(r["orders"]) == 12
        )
        assert r["bitwise"] == 80 * len(p["choices"])
        ctl = min(range(5), key=lambda i: median(s[i]))
        ranked = []
        for i, method in enumerate(r["specs"]):
            base = r["specs"].index(origin(method)) if i >= 5 else i
            score = min(gain(s, i, j) for j in range(5))
            rows.append(
                {
                    "m": r["m"],
                    "slot": i,
                    "us": median(s[i]),
                    "stock_us": median(s[0]),
                    "current_us": median(s[2]),
                    "fastest_control_us": median(s[ctl]),
                    "baseline_us": median(s[base]),
                    "baseline_saved_pct": gain(s, i, base),
                    "min_saved_pct": score,
                    "spec": json.dumps(method, sort_keys=True),
                }
            )
            if i >= 5:
                ranked.append((score, i))
        score, idx = max(ranked)
        print(
            r["m"],
            *[round(median(s[j]), 3) for j in (0, 2, 3, 4, idx)],
            round(score, 2),
            r["specs"][idx],
        )
        if score > 1.0:
            winners[key] = {"current": r["specs"][ctl], "candidate": r["specs"][idx]}
    records("visit_screen", rows)
    save("visit_hold", winners)


def audit():
    import csv

    from .strip_walk import dynamic
    from .traffic_walk import parse

    info = []
    with (ROOT / "visit_strip_isa.csv").open() as f:
        records_in = list(csv.DictReader(f))
    for r in records_in:
        if r["spills"] != "0":
            continue
        m = int(r["m"])
        spec = next(s for s in pool(m) if all(r[k] == str(v) for k, v in s.items()))
        text = (ROOT / ("visit_" + r["digest"][:16] + ".asm")).read_text()
        code, digest = parse(text)
        assert digest == r["digest"]
        d = dynamic(code, m, spec)
        for field in ("expected_wmma", "expected_loads", "expected_stores"):
            assert d[field] == int(r[field])
        info.append({"m": m, "digest": digest, **d})
    records("visit_paths", info)
    print(len(info), "dynamic paths verified")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--choose", action="store_true")
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    if args.offline:
        inspect()
    elif args.choose:
        choose()
    elif args.audit:
        audit()
    else:
        for m in WIDTHS:
            print(m, len({(str(origin(s)), layout(m, s)) for s in pool(m)}))
