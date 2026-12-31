"""Build the supplemental long-prefill screen for the registered gfx1151 kernel."""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import median
from unittest.mock import patch

from plans import root, runs
from rank import mm

LAB = Path(__file__).resolve().parent
SHAPES = list(csv.DictReader((root.parent / "tuning_shapes.csv").open()))
LONG = (256, 512, 1024, 1856, 2048, 4096, 6336, 8192)
INKLING_DOWN = {32, 33, 131, 147, 156, 158, 159, 160, 167, 172, 173, 174}
QWEN = {24, 93, 109, 110, 111, 112, 116, 117, 118, 119, 120, 154}
PLAN = runs / "vector_grid.json"
RESULTS = runs / "vector.jsonl"


def shapes():
    # Use the measured discovery keys, including the exact loaded weight
    # stride, and the same compact sink projections as the full matrix.
    pitches = {}
    for tag in ("p0", "dense"):
        with (runs / f"{tag}.jsonl").open() as f:
            for r in map(json.loads, f):
                if r["layout"] != "loaded":
                    continue
                sid = r["id"]
                assert pitches.setdefault(sid, r["stride"]) == r["stride"]
    for row in SHAPES:
        sid, n, k = (int(row[key]) for key in ("id", "n", "k"))
        if row["kind"] != "dense" or n % 128 or k % 64:
            continue
        if k > 2560 and sid not in INKLING_DOWN | QWEN | mm:
            continue
        assert pitches[sid] == k + (64 if k % 1024 == 0 else 0)
        for pitch in (pitches[sid], k) if sid in mm else (pitches[sid],):
            if k <= 1536 or sid in (111, 112, 117):
                ms = LONG
            elif sid in mm:
                ms = (512, 2048, 4096, 8192)
            elif k <= 3072:
                ms = (512, 2048, 8192)
            else:
                ms = (2048, 8192)
            for m in ms:
                yield sid, f"gfx1151/{m}/{n}/{k}/{pitch}", m, n, k


def dpp(bm, bk, specialize=0):
    return {
        "kernel": "vector_store",
        "exchange": True,
        "group_tile_m": bm,
        "stage_k": bk,
        "group_m": 4,
        "specialize": specialize,
    }


def options(sid, key, m, n, k, tested):
    # The two strongest DPP shapes use 64x128 K32 for low VGPR pressure
    # and 128x128 K64 for better operand reuse. Keep each key at 3 or less.
    low = dpp(64, 32)
    wide = dpp(128, 64)
    if sid == 112 and m >= 4096:
        wide = dpp(64, 64, specialize=2)
    direct = {
        "kernel": "vector_store",
        "group_m": 1 if k <= 1024 and m >= 2048 else 4,
        "permute_load": False,
        "store_cache": 3,
    }
    if key in tested and (sid, m) != (111, 8192):
        direct = tested[key][0]
    if (sid, m) == (111, 8192):
        return [direct, tested[key][0], low]
    if m % 128:
        return [direct, low]
    if k > 3072:
        return [low, wide]
    return [direct, low, wide]


def plan():
    tested = json.loads((LAB / "native_hold.json").read_bytes())
    grid = {}
    count = Counter()
    for sid, key, m, n, k in shapes():
        configs = options(sid, key, m, n, k, tested)
        assert key not in grid and len(configs) <= 3
        assert all(m % cfg.get("group_tile_m", 64) == 0 for cfg in configs)
        grid[key] = configs
        count[sid] += 1
    assert set(count) >= INKLING_DOWN | QWEN | mm
    print("cases per target", dict(count))
    print(
        len(count), "targets", len(grid), "keys", sum(map(len, grid.values())), "trials"
    )
    return grid


def preflight(grid):
    from preflight import Runtime

    production = root / "rdna_linear/vector_store.py"
    assert production.read_bytes() == (LAB / "staging/vector_store.py").read_bytes()
    runtime = Runtime()
    with patch.dict(sys.modules, runtime.modules()):
        for key, specs in grid.items():
            for spec in specs:
                assert runtime.check(key, spec, "bf16") == 1
    print("Production preflight passed")


def verify(grid):
    with RESULTS.open() as records:
        results = list(map(json.loads, records))
    assert len(grid) == len(results) and set(grid) == {r["route"] for r in results}
    count = Counter()
    expected = {key: sid for sid, key, *_ in shapes()}
    faster = Counter()
    ids = set()
    maximum = 0
    for r in results:
        key = r["route"]
        assert expected[key] == r["id"]
        assert (r["m"], r["n"], r["k"], r["stride"]) == tuple(
            map(int, key.split("/")[1:])
        )
        compact = r["id"] in mm and r["k"] == r["stride"]
        assert r["layout"] == ("compact" if compact else "loaded")
        assert (r["count"], r["rounds"], r["seed"]) == (1, 5, 377981)
        data = r["results"]
        assert [v["spec"] for v in data[:2]] == ["vllm", "torch"]
        measured = [v for v in data[2:] if v["spec"]["kernel"] == "vector_store"]
        assert [v["spec"] for v in measured] == grid[key]
        for v in data:
            assert min(v["samples"]) > 0 and len(v["samples"]) == r["rounds"]
            assert v["us"] == median(v["samples"]) and v["group"] == 0
        maximum = max(maximum, max(v["rel_l2"] for v in data))
        assert maximum < 0.003
        candidate = min(measured, key=lambda v: v["us"])
        best = candidate["us"]
        for ref in data[:2]:
            count[ref["spec"]] += best < 0.98 * ref["us"]
        if best < 0.98 * min(ref["us"] for ref in data[:2]):
            faster["DPP" if candidate["spec"].get("exchange") else "direct"] += 1
            ids.add(r["id"])
    print("Complete discovery screen, max sampled relative L2", maximum)
    print("Screen only, over 2% below each control", dict(count))
    print("Over 2% below both", dict(faster), "across", len(ids), "target IDs")


def verify_isa(grid):
    """Check exact packaged binaries, including dynamic shape reuse."""

    def signature(key, cfg):
        return key, tuple(sorted(cfg.items()))

    by_spec = {}
    with (LAB / "registered.csv").open() as f:
        for row in csv.DictReader(f):
            cfg = json.loads(row["spec"])
            sig = signature(row["key"], cfg)
            assert sig not in by_spec and row["part"] == "0"
            assert row["wavefront_size"] == "32"
            assert not any(
                int(row[k])
                for k in (
                    "scratch",
                    "private_segment_fixed_size",
                    "vgpr_spill_count",
                    "sgpr_spill_count",
                )
            ), sig
            if row["kernel"] == "vector_store":
                assert int(row["stores"]) == (32 if cfg.get("exchange") else 16)
            by_spec[sig] = row
    for key, configs in grid.items():
        for cfg in configs:
            assert signature(key, cfg) in by_spec
    matched = 0
    with (LAB / "native_isa.jsonl").open() as f:
        for row in map(json.loads, f):
            if row["spec"].get("schedule"):
                continue
            deployed = by_spec[signature(row["key"], row["spec"])]
            assert deployed["digest"] == row["stats"]["digest"]
            matched += 1
    assert matched == 93
    print(matched, "registered binaries match private replay")
    with (LAB / "focus_isa.jsonl").open("w") as f:
        for key, configs in json.loads((LAB / "focus.json").read_bytes()).items():
            for idx, cfg in enumerate(configs):
                row = by_spec[signature(key, cfg)]
                result = {
                    "key": key,
                    "idx": idx,
                    "shape": list(map(int, key.split("/")[1:])),
                    "spec": cfg,
                    "stats": {k: int(v) for k, v in row.items() if v.isdecimal()},
                }
                print(json.dumps(result), file=f)
    for name in ("direct", "DPP"):
        rows = [
            r
            for r in by_spec.values()
            if r["kernel"] == "vector_store"
            and bool(json.loads(r["spec"]).get("exchange")) == (name == "DPP")
        ]
        vgprs = [int(r["vgpr_count"]) for r in rows]
        print(
            name,
            len(rows),
            "signatures",
            len({r["digest"] for r in rows}),
            "binaries, no scratch, VGPR range",
            min(vgprs),
            max(vgprs),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--isa", action="store_true")
    args = parser.parse_args()
    table = plan()
    if args.write:
        preflight(table)
        with PLAN.open("x") as dest:
            print(json.dumps(table, sort_keys=True, separators=(",", ":")), file=dest)
    if args.verify:
        assert table == json.loads(PLAN.read_bytes())
        verify(table)
    if args.isa:
        assert table == json.loads(PLAN.read_bytes())
        verify_isa(table)
