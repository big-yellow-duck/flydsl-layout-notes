"""Verify paired layer times and spill metadata for dot, short WMMA and scheduling comparisons."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean

import dot_shapes
import fence_shapes
import fragment_shapes
import fused_shapes
import halves_shapes
import peak_shapes
import read_shapes
import tall_shapes
import word_shapes
from cache_results import collect
from catalog import HERE, PROJECTIONS, TOKENS
from hints import VERSIONS
from panel_results import combine, refresh_catalog
from short import write_csv
from wave_results import archive


def validate(run, prev, grid):
    fused = grid not in (fence_shapes, fragment_shapes, word_shapes, tall_shapes)
    assert {p for p, h in run["sha256"].items() if prev["sha256"][p] != h} == {
        "rdna4/activation.py" if fused else "rdna4/wmma.py"
    }
    builds = {}
    for row in run["isa"]:
        before = row["previous"]
        if grid is halves_shapes or (grid is peak_shapes and row["n"] == 576):
            assert row["peak_checks"] == 2 * row["k"] // (
                row["activation"][0] * (32 // row["rows"])
            )
        if grid is read_shapes:
            assert before["nt_loads"] == 0
            assert row["nt_loads"] == 4 * row["nt_ht_loads"]
            assert row["nt_ht_loads"] > 0
            assert row["nt_loads"] + row["nt_ht_loads"] == before["nt_ht_loads"]
        for key in ("n", "k", "sizes", "rows", "activation"):
            assert before[key] == row[key]
        for t in (before, row):
            if fused:
                if grid is dot_shapes:
                    assert t["rows"] == 1 and t["activation"] in ([16, 4], [16, 8])
                elif grid is halves_shapes:
                    assert t["rows"] in (2, 8)
                    assert t["activation"] == ([56, 16] if t["rows"] == 2 else [64, 16])
                    assert (
                        t["group_segment_fixed_size"]
                        <= before["group_segment_fixed_size"]
                    )
                else:
                    assert t["rows"] in (
                        (8, 16) if grid in (peak_shapes, read_shapes) else (16,)
                    )
            else:
                assert before["schedule"] == row["schedule"]
                assert (
                    t["loads"] > 0
                    and t["hint"] == t["schedule"]["right_cache_modifier"]
                )
            assert not any(
                t[x]
                for x in (
                    "vgpr_spill_count",
                    "sgpr_spill_count",
                    "private_segment_fixed_size",
                    "scratch_ops",
                )
            )
        for m in row["sizes"]:
            key = (m, row["n"], row["k"])
            assert key not in builds
            if grid is halves_shapes:
                assert grid.route(*key) == f"rows{row['rows']}"
            builds[key] = row
    groups = defaultdict(list)
    for r in run["pairs"]:
        m, n, k = r["m"], r["n"], r["k"]
        assert r["schedule"] == r["previous"]
        assert r["exact"] and 0 <= r["relative_l2"] < 0.005
        assert (
            r["rotation"] % 2 == 0 and r["rotation"] * n * k * 9 // 16 >= 128 * 1024**2
        )
        for name in ("previous_layer", "after_layer"):
            assert len(r[name]) == 13 and min(r[name]) > 0
        groups[m, n, k].append(r)
    assert set(groups) == {(m, n, k) for n, k, ms in grid.cases() for m in ms}
    if grid is halves_shapes:
        assert set(builds) == {(m, n, k) for n, k, ms in grid.audit_cases() for m in ms}
        assert all((key in builds) == (grid.route(*key) != "control") for key in groups)
    else:
        assert set(builds) == {key for key in groups if grid.route(*key) != "control"}
    for key, (a, b) in groups.items():
        assert {a["gpu"], b["gpu"]} == {0, 1} and a["reverse"] != b["reverse"]
        assert all(a[x] == b[x] for x in ("activation", "schedule", "seed", "rotation"))
        if key not in builds:
            continue
        if grid is halves_shapes:
            assert grid.route(*key) == f"rows{builds[key]['rows']}"
            assert a["activation"] == builds[key]["activation"]
        elif grid is dot_shapes:
            assert a["activation"] == builds[key]["activation"]
            hints = {
                "both": ("NT", "NT"),
                "weights": ("NT", None),
                "split": ("NT_HT", "RT_NT"),
            }
            for name, hint in zip(
                ("weight_hints", "scale_hints"), hints[grid.route(*key)]
            ):
                assert not builds[key]["previous"][name]
                expected = [hint] * a["activation"][1] if hint else []
                assert builds[key][name] == expected
        elif grid in (read_shapes, peak_shapes):
            tag = "read" if grid is read_shapes else "peak"
            assert grid.route(*key) == f"{tag}{builds[key]['rows']}"
            assert a["activation"] == builds[key]["activation"]
        elif fused:
            assert builds[key]["rows"] == 16
            assert (
                a["activation"]
                == builds[key]["activation"]
                == [128, 64 if grid.route(*key) == "fused64" else 32]
            )
        else:
            schedule = a["schedule"]
            assert builds[key]["schedule"] == schedule
            assert a["activation"] and a["activation"][1] == 0
            if grid in (word_shapes, tall_shapes):
                current = builds[key]
                assert (
                    schedule["group_tile_m"]
                    == (
                        128
                        if grid is tall_shapes and grid.route(*key) != "short"
                        else 64
                    )
                    and not schedule["right_in_registers"]
                )
                assert schedule["right_cache_modifier"] in (1, 5)
                assert (
                    current["group_segment_fixed_size"]
                    == current["previous"]["group_segment_fixed_size"]
                )
                assert (
                    current["lds_scale_bytes"]
                    == current["previous"]["selected_bytes"]
                    == 0
                )
                assert (
                    4 * current["selected_bytes"]
                    == 3 * current["scale_conversions"]
                    > 0
                )
                assert (
                    current["scale_conversions"]
                    == current["previous"]["scale_conversions"]
                )
                continue
            assert schedule["split_k"] == 1 and schedule["right_cache_modifier"] == 1
            if grid.route(*key) == "scale":
                assert schedule["group_tile_m"] == 32 and schedule["stage_k"] == 64
                assert schedule["right_in_registers"]
                current = builds[key]
                before = current["previous"]
                assert before["load8"] > 0 and current["load8"] == 0
                assert 4 * (current["load32"] - before["load32"]) == before["load8"]
            elif grid.route(*key) == "fragment":
                assert schedule["group_tile_m"] == 64 and schedule["stage_k"] == 64
                assert schedule["k_unroll"] == 2 and schedule["waves_per_group_n"] == 4
            elif grid.route(*key) == "local":
                assert schedule["workgroup_split_k"] == 2
            else:
                assert schedule["group_tile_n"] == 64 and schedule["stage_k"] == 128
                assert schedule["waves_per_group_m"] == (
                    2 if grid.route(*key) == "square" else 1
                )
    return groups, builds


def confirm_replay(args):
    """Check the two larger rotations against the selected builds."""
    grid, base = (
        (word_shapes, "lds-words") if args.confirm_words else (dot_shapes, "dot-stream")
    )
    name = base + "-repeat"
    primary = archive(base)
    if args.data:
        runs = {}
        for v, directory in zip(VERSIONS, args.data):
            run = collect(directory, args.backend)
            assert run["sha256"] == primary[v]["sha256"]
            runs[v] = run["pairs"]
    else:
        runs = archive(name)
    devices = archive("initial")["devices"]
    expected = {
        (m, n, k) for n, k, ms in grid.cases() for m in grid.confirm_cases(n, k, ms)
    }
    records = []
    for v in VERSIONS:
        original = {(r["m"], r["n"], r["k"], r["gpu"]): r for r in primary[v]["pairs"]}
        for gib in (1, 2):
            groups = defaultdict(list)
            for pair in runs[v]:
                r = pair if gib == 1 else pair["large"]
                key = (r["m"], r["n"], r["k"])
                old = original[(*key, r["gpu"])]
                assert old["seed"] != r["seed"] and old["reverse"] != pair["reverse"]
                assert pair["reverse"] != pair["large"]["reverse"]
                assert r["exact"] and 0 <= r["relative_l2"] < 0.005
                assert old["activation"] == r["activation"]
                assert old["schedule"] == r["schedule"] == r["previous"]
                assert (
                    r["rotation"] % 2 == 0
                    and r["rotation"] * r["n"] * r["k"] * 9 // 16 >= gib * 1024**3
                )
                for field in ("previous_layer", "after_layer"):
                    assert len(r[field]) == 13 and min(r[field]) > 0
                groups[key].append(r)
            assert set(groups) == expected
            for key, (a, b) in sorted(groups.items()):
                assert {a["gpu"], b["gpu"]} == {0, 1}
                assert a["seed"] == b["seed"] and a["reverse"] != b["reverse"]
                result = combine(v, key, [a, b], devices)
                result["path"] = "model" if key[1:] in PROJECTIONS else "boundary"
                result["minimum_gib"] = gib
                records.append(result)
    if args.data:
        (HERE / f"gfx1201-vllm-{name}.json.gz").write_bytes(
            gzip.compress(json.dumps(runs, separators=(",", ":")).encode(), mtime=0)
        )
    write_csv(name, "", records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fused", action="store_true")
    mode.add_argument("--peaks", action="store_true")
    mode.add_argument("--reads", action="store_true")
    mode.add_argument("--confirm-words", action="store_true")
    mode.add_argument("--tall", action="store_true")
    mode.add_argument("--lds-words", action="store_true")
    mode.add_argument("--fragment", action="store_true")
    mode.add_argument("--halves", action="store_true")
    mode.add_argument("--dot-stream", action="store_true")
    mode.add_argument("--confirm-dot", action="store_true")
    parser.add_argument("--backend", type=Path)
    parser.add_argument("--data", type=Path, nargs=2, metavar=("DIR041", "DIR055"))
    args = parser.parse_args()
    if bool(args.data) != bool(args.backend):
        parser.error("provide both --backend and --data")
    if args.confirm_dot or args.confirm_words:
        confirm_replay(args)
        return
    grid = fused_shapes if args.fused else fence_shapes
    name, previous = ("fused-fence", "fence") if args.fused else ("fence", "band")
    if args.peaks:
        grid, name, previous = peak_shapes, "peaks", "fused-fence"
    if args.reads:
        grid, name, previous = read_shapes, "short-reads", "peaks"
    if args.tall:
        grid, name, previous = tall_shapes, "tall-words", "lds-words"
    if args.lds_words:
        grid, name, previous = word_shapes, "lds-words", "dot-stream"
    if args.fragment:
        grid, name, previous = fragment_shapes, "fragment-scale", "short-reads"
    if args.dot_stream:
        grid, name, previous = dot_shapes, "dot-stream", "halves"
    if args.halves:
        grid, name, previous = halves_shapes, "halves", "fragment-scale"
    runs = (
        {v: collect(folder, args.backend) for v, folder in zip(VERSIONS, args.data)}
        if args.data
        else archive(name)
    )
    devices = archive("initial")["devices"]
    prev = archive(previous)
    pairs = []
    for v in VERSIONS:
        groups, builds = validate(runs[v], prev[v], grid)
        two_rotations = grid in (
            read_shapes,
            fragment_shapes,
            halves_shapes,
            dot_shapes,
            word_shapes,
            tall_shapes,
        )
        if two_rotations:
            large = dict(runs[v], pairs=[r["large"] for r in runs[v]["pairs"]])
            validate(large, prev[v], grid)
        paths = defaultdict(list)
        for key, rows in sorted(groups.items()):
            m, n, k = key
            path = grid.route(m, n, k)
            p = combine(v, key, rows, devices)
            if two_rotations:
                for r in rows:
                    t = r["large"]
                    assert r["reverse"] != t["reverse"]
                    assert all(
                        r[k] == t[k]
                        for k in (
                            "gpu",
                            "m",
                            "n",
                            "k",
                            "seed",
                            "schedule",
                            "activation",
                            "relative_l2",
                        )
                    )
                    assert t["rotation"] * n * k * 9 // 16 >= 1024**3
                data = combine(v, key, [r["large"] for r in rows], devices)
                for col in (
                    "layers",
                    "previous_us",
                    "after_us",
                    "paired_change_pct",
                    "wins",
                    "previous_ideal_pct",
                    "previous_fused_pct",
                    "after_ideal_pct",
                    "after_fused_pct",
                ):
                    p["large_" + col] = data[col]
            p["route"] = path
            if path != "control":
                p["path"] = "model" if (n, k) in PROJECTIONS else "boundary"
            build = builds.get(key, {})
            p["previous_vgprs"] = build.get("previous", {}).get("vgpr_count", "")
            p["after_vgprs"] = build.get("vgpr_count", "")
            pairs.append(p)
            paths[path].append(1 + p["paired_change_pct"] / 100)
        for tag, x in paths.items():
            print(
                v, tag, sum(t < 1 for t in x), len(x), f"{geometric_mean(x) - 1:+.2%}"
            )
    if args.data:
        (HERE / f"gfx1201-vllm-{name}.json.gz").write_bytes(
            gzip.compress(json.dumps(runs, separators=(",", ":")).encode(), mtime=0)
        )
    write_csv(name, "", pairs)
    catalog = {
        (m, n, k)
        for m in TOKENS
        for n, k in PROJECTIONS
        if grid.route(m, n, k) != "control"
    }
    if args.halves:
        previous = "fragment-scale-full"
    if args.tall:
        previous = "lds-words-isolated"
    refresh_catalog(
        pairs,
        devices,
        name=name,
        previous="peaks-full" if args.reads else previous,
        changed=catalog,
    )


if __name__ == "__main__":
    main()
