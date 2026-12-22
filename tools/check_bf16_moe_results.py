"""Recompute recorded BF16 MoE graph comparisons and verify the lesson sources.

Run with Python 3.10+ and the standard library. The check reads the original
samples and source files. It needs no GPU.
"""

import csv
import hashlib
import json
import math
from itertools import pairwise
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
MOE = ROOT / "lessons/01-gpu-programming/15-bf16-moe"
EXPERIMENTS = ROOT / "experiments/bf16-expert-ownership"
SHORT = MOE / "expert-ownership/results"
LONG = MOE / "prefil/results"
MEDIUM = MOE / "prefil/medium/results"
SONIC = "aiter-sonicmoe"
SONIC_COMMIT = "d89924130f6f7304b5d4a0c89b4dbde08f4af318"


def require(condition, context):
    if not condition:
        raise ValueError(context)


def compare(previous, current):
    wins = sum(y < x for x, y in zip(previous, current, strict=True))
    old, new = median(previous), median(current)
    return wins, round(old / new, 4), new < old and 2 * wins > len(current)


def required_pairs(order, track):
    if SONIC in order:
        require(len(order) == 2 and order[-1] == SONIC, order)
        return [(SONIC, order[0])]
    stages = [name for name in order if name != "vllm-triton"]
    if track == "controls":
        return [(name, stages[-1]) for name in stages[:-1]]
    pairs = list(pairwise(stages))
    if "vllm-triton" in order:
        pairs.append(("vllm-triton", stages[-1]))
    return pairs


def check_profile(path, report):
    """Match every counter row to its backend, case and warmed call."""
    calls = report["options"]["profile"]
    expected = (
        (label, name, str(i + 1))
        for label, case in report["cases"].items()
        for name in case.get("order", report["order"])
        for i in range(calls)
    )
    with path.with_suffix(".csv").open() as f:
        for row, key in zip(csv.DictReader(f), expected, strict=True):
            context = (path, key)
            require((row["case"], row["backend"], row["call"]) == key, context)
            label, name, _ = key
            schedules = report["cases"][label].get("schedules", {})
            launches = int(row["launches"])
            if name == SONIC:
                require(launches == 9, context)
                require(int(row["projection_threads"]) == 512, context)
            if row.get("projection_instructions"):
                instructions = float(row["projection_instructions"])
                require(0 < instructions <= float(row["total_instructions"]), context)
            if row.get("first_projection_instructions"):
                for count, units in (
                    ("projection_instructions", "instructions"),
                    ("projection_wave_cycles", "wave_cycles"),
                ):
                    first = float(row["first_projection_" + units])
                    second = float(row["second_projection_" + units] or 0)
                    require(first > 0 and second >= 0, context)
                    require(first + second == float(row[count]), context)
                    if name in schedules or name in ("vllm-triton", SONIC):
                        require(second > 0, context)
            if name in schedules:
                mixed = "fuse_rows" in schedules[name]
                require(launches == (8 if mixed else 7), context)
                if mixed:
                    require(float(row["fused_waves"]) > 0, context)
            for field in (
                "FETCH_SIZE",
                "SQ_WAVES_sum",
                "SQ_INSTS_LDS_sum",
                "SQ_WAVE_CYCLES_sum",
            ):
                value = float(row[field])
                require(math.isfinite(value) and value >= 0, (context, field))
            if row.get("reduction_instructions"):
                require(float(row["reduction_instructions"]) > 0, context)
                require(float(row["reduction_wave_cycles"]) > 0, context)


def check_sonic(path, report):
    options = report["options"]
    controls = report["sonicmoe"]
    require(controls["commit"] == SONIC_COMMIT, path)
    require(report["arch"] == "gfx1151" and not report["hsa_override"], path)
    for projection in ("gate_up", "down"):
        require(
            controls[projection]
            == {
                "BLOCK_M": 256,
                "BLOCK_N": 128,
                "BLOCK_K": 64,
                "GROUP_SIZE_M": 8,
                "num_warps": 16,
                "num_stages": 2,
            },
            path,
        )
    first = next(iter(report["cases"].values()))
    require(
        first["adapter"]
        == {
            "tokens": min(first["shape"][0], 32),
            "equal_outputs": True,
            "equal_counts": True,
        },
        path,
    )
    matched = options.get("match_rounding", False)
    require(matched == ("rounding_sha256" in report), path)
    if matched:
        patch = EXPERIMENTS / "sonicmoe/rounding.patch"
        require(
            report["rounding_sha256"]["patch"]
            == hashlib.sha256(patch.read_bytes()).hexdigest(),
            path,
        )
    for label, case in report["cases"].items():
        tokens = int(label[1:].rstrip("srh"))
        require(case["shape"] == [tokens, 2048, 256, 512, 8], (path, label))
        require(case["order"][-1] == SONIC, (path, label))
        if not options["profile"]:
            between = case["between"]
            require(0 <= between["rmse"] <= between["max_abs"], (path, label))
            require(0 <= between["outside_tolerance"] <= tokens * 2048, (path, label))
            if matched:
                require(between["outside_tolerance"] == 0, (path, label))


def check_report(path, sources, *, progression):
    report = json.loads(path.read_text())
    if "source_sha256" not in report:
        # The per-slot numerical diagnostic contains no timing data.
        require("cases" not in report, path)
        return 0
    hashes = report["source_sha256"]
    if isinstance(hashes, str):
        hashes = {Path(report["source"]).parent.name: hashes}
    for name, digest in hashes.items():
        require(sources[name] == digest, f"{path} differs from {name}/solution.py")
    options = report["options"]
    require(list(report["cases"]) == options["cases"], path)
    if "sonicmoe" in report:
        check_sonic(path, report)
    if options.get("profile"):
        check_profile(path, report)
        return 0
    count = 0
    for label, case in report["cases"].items():
        context = f"{path} {label}"
        g = case["graph"]
        samples = g["samples_us"]
        if (
            progression
            or "sonicmoe" in report
            or options.get("track") == "grouped-only"
        ):
            order = case.get("order", report["order"])
            require(list(samples) == order, context)
            pairs = [(p["baseline"], p["candidate"]) for p in g["comparisons"]]
            require(pairs == required_pairs(order, options.get("track")), context)
            if label.startswith("q"):
                tokens = int(label[1:].rstrip("srh"))
                require(case["shape"] == [tokens, 2048, 256, 512, 8], context)
        require(
            set(samples) == set(case["max_abs_error"]) == set(g["median_us"]), context
        )
        for name, values in samples.items():
            require(
                len(values) == options["rounds"]
                and all(math.isfinite(v) and v > 0 for v in values),
                context,
            )
            require(median(values) == g["median_us"][name], f"{context} {name}")
        require(g["comparisons"], context)
        for pair in g["comparisons"]:
            previous = samples[pair["baseline"]]
            current = samples[pair["candidate"]]
            require(
                compare(previous, current)
                == (pair["wins"], pair["speedup"], pair["passed"]),
                f"{context} {pair}",
            )
            if progression:
                require(pair["passed"], f"{context} failed the promotion test")
            count += 1
    return count


def check_course(path, *, last=7):
    by_case = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            series = [float(row[f"us_{i}"]) for i in range(1, 10)]
            require(median(series) == float(row["median_us"]), (path, row["lesson"]))
            case = row["tokens"], row["routing"]
            by_case.setdefault(case, []).append((row["lesson"], series))
    require(len(by_case) == 4, path)
    for case, runs in by_case.items():
        require(
            [name[:2] for name, _ in runs] == [f"{i:02d}" for i in range(last + 1)],
            (path, case),
        )
        for (_, old), (name, new) in pairwise(runs):
            require(compare(old, new)[2], (path, case, name))
    return sum(len(runs) - 1 for runs in by_case.values())


def check_grid_stride():
    """Rebuild the live tile counts and the four workers from the input fixtures."""
    folder = EXPERIMENTS / "04-grid-stride"
    example = json.loads((folder / "example.json").read_text())["cases"]["example"]
    m = example["tile"]["block_m"]
    owners = []
    counts = []
    for expert, tokens in enumerate((256, 32, 96, 128)):
        count = (tokens + m - 1) // m
        owners.extend([expert] * count)
        counts.append(count)
    require(counts == example["tiles_by_expert"] == [8, 1, 3, 4], example["shape"])
    workers = [owners[start::4] for start in range(4)]
    require(workers == example["experts_per_worker"], workers)
    require(all(len(w) == 4 for w in workers), workers)

    report = json.loads((folder / "graphs.json").read_text())
    for label, case in report["cases"].items():
        t, h, e, i, k = case["shape"]
        m = case["tile"]["block_m"]
        n = case["tile"]["block_n"]
        # Permuting expert labels preserves the total and maximum tile counts.
        counts = [0] * e
        for token in range(t):
            base = token * (token % 5 == 0) if label.endswith("s") else token * k
            for slot in range(k):
                counts[(base + slot) % e] += 1
        tiles = [(v + m - 1) // m for v in counts]
        require(sum(tiles) == case["row_tiles"], label)
        require(max(tiles) == case["max_tiles_per_expert"], label)
        tasks = [sum(tiles) * ((size + n - 1) // n) for size in (i, h)]
        require(tasks == case["projection_tasks"], label)
        for total in tasks:
            for grid in report["options"]["workers"]:
                lengths = [len(range(start, total, grid)) for start in range(grid)]
                require(
                    sum(lengths) == total and max(lengths) - min(lengths) <= 1, label
                )


def check_sonic_controls():
    """Replay changes and alternative launch settings are experimental controls."""
    folder = EXPERIMENTS / "sonicmoe"
    tests = {}
    with (folder / "changed-routing.csv").open() as f:
        for row in csv.DictReader(f):
            tokens = int(row["tokens"])
            require(int(row["elements"]) == tokens * 2048, row)
            require(0 <= int(row["different_elements"]) <= tokens * 2048, row)
            tests.setdefault(tokens, []).append(row)
    require(len(tests) == 13, folder)
    for rows in tests.values():
        require(
            [row["routing"] for row in rows]
            == ["balanced", "skewed", "hot", "random", "router", "restored"],
            rows[0],
        )
        require(rows[0] == {**rows[-1], "routing": "balanced"}, rows[0])
    for path, layout in (("tiles.csv", "vllm"), ("tiles-kn.csv", "expert-kn")):
        series = {}
        with (folder / path).open() as f:
            for row in csv.DictReader(f):
                measurements = list(map(float, row["samples_us"].split()))
                require(len(measurements) == int(row["rounds"]), row)
                require(all(math.isfinite(v) and v > 0 for v in measurements), row)
                require(median(measurements) == float(row["median_us"]), row)
                require(row["layout"] == layout, row)
                case = row["case"]
                if row["tile"] == "flydsl-matched":
                    require(case not in series, row)
                    series[case] = measurements
                else:
                    wins, speedup, _ = compare(measurements, series[case])
                    require(wins == int(row["flydsl_paired_wins"]), row)
                    require(speedup == float(row["flydsl_speedup"]), row)
        require(len(series) == 9, path)
    diagnostic = json.loads((folder / "rounding.json").read_text())["q1023"]
    require(
        diagnostic["outside_original"] == 1 and diagnostic["outside_matched"] == 0,
        folder,
    )
    r = diagnostic["first_differences"][0]
    require(
        r["arithmetic"]["round_silu/weight_first"]["output"]
        == r["original"]
        == r["torch_original"],
        folder,
    )
    require(
        r["arithmetic"]["fp32_silu/round_down_first"]["output"]
        == r["matched"]
        == r["sonic"]
        == r["torch_sonic"],
        folder,
    )


def check_screening():
    count = 0
    with (EXPERIMENTS / "screening.csv").open() as f:
        for row in csv.DictReader(f):
            series = list(map(float, row["samples_us"].split()))
            require(
                len(series) == int(row["rounds"])
                and median(series) == float(row["median_us"]),
                (row["sweep"], row["case"], row["variant"]),
            )
            count += 1
    return count


def main():
    sources = {
        p.parent.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for directory in (MOE, EXPERIMENTS)
        for p in directory.rglob("solution.py")
    }
    check_grid_stride()
    check_sonic_controls()
    retained = sum(
        check_report(p, sources, progression=True)
        for folder in (SHORT, LONG, MEDIUM)
        for p in folder.rglob("*.json")
    )
    retained += sum(
        check_course(SHORT / name) for name in ("gfx1151.csv", "gfx1151-confirm.csv")
    )
    retained += check_course(SHORT / "gfx1151-08.csv", last=8)
    experimental = sum(
        check_report(p, sources, progression=False) for p in EXPERIMENTS.rglob("*.json")
    )
    print(f"Confirmed {retained} passing comparisons in the lesson reports.")
    print(
        f"Recomputed {experimental} experimental comparisons and {check_screening()} screening medians."
    )


if __name__ == "__main__":
    main()
