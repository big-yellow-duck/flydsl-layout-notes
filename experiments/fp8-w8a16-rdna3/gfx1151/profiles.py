"""Generate a deterministic dispatch table from independently timed tiles."""

import argparse
import csv
import gzip
import json
from bisect import bisect_left
from collections import Counter, defaultdict
from math import ceil
from pathlib import Path
from statistics import geometric_mean, median

from workload import (
    CASES,
    MS,
    PEAK_BW,
    PEAK_TF,
    PREFILLS,
    RESULTS,
    digest,
    plan_digest,
    roof,
    trial_rows,
)

CEILINGS = tuple(sorted({16, *[m for m in MS if m >= 32], *PREFILLS}))
SOURCE = RESULTS.parent.parent / "adaptive" / "gfx1151.py"
START = "# Begin measured profiles\n"
END = "# End measured profiles\n"


def ceiling(m):
    return CEILINGS[bisect_left(CEILINGS, m)]


def eligible(tiles, scores, k, limit):
    """Limit rounding drift on long reductions, especially during decoding."""
    if k < 16384:
        return scores
    partials = {
        i: score
        for i, score in scores.items()
        if 0 < tiles[i]["accumulation_k"] <= 1024
    }
    if limit <= 64 or k >= 32768:
        return partials
    # At larger M the extra accumulator can spill. Prefer it when it costs
    # at most 1.5% and preserves any win over the target threshold.
    best = max(scores.values())
    floor = max(best / 1.015, 85.0) if best >= 85 else best / 1.015
    return partials if partials and max(partials.values()) >= floor else scores


def score(row, spec):
    c = CASES[row["key"]]
    n, k = c["n"], c["k"]
    m = row["m"]
    ideal = roof(m, n, k, 1 if c["scalar"] else n)
    assert abs(ideal - row["roof_us"]) < 1e-7
    expected_ids = {str(i) for i in row["tiles"]}
    assert set(row["errors"]) == set(row["samples_us"]) == expected_ids
    assert all(x <= 1 for x in row["errors"].values())
    outcomes = {}
    for t in row["tiles"]:
        tile = spec[t]
        assert ceil(m / tile["block_m"]) % tile["group_m"] == 0
        assert k % (tile["stage_k"] * tile["split_k"]) == 0
        if tile["accumulation_k"]:
            assert k % (tile["accumulation_k"] * tile["split_k"]) == 0
        samples = sorted(row["samples_us"][str(t)])
        assert len(samples) >= 3 and samples[0] > 0
        # Give the slower quartile some weight to break unstable ties.
        outcomes[t] = (
            100 * ideal / (0.8 * median(samples) + 0.2 * samples[3 * len(samples) // 4])
        )
    return (n, k), outcomes


def candidates(doc):
    # Use one panel for every token count. Compare tiles only where they
    # were checked against the same set of shapes and scale granularities.
    expected = defaultdict(set)
    for key, case in CASES.items():
        shape = case["n"], case["k"]
        expected[shape].update((key, m) for m in trial_rows(key))
    seen = defaultdict(set)
    groups = defaultdict(list)
    for row in doc["cases"]:
        shape, scores = score(row, doc["tiles"])
        point = row["key"], row["m"]
        observations = seen[shape, row["panel"]]
        assert point not in observations and point in expected[shape]
        observations.add(point)
        groups[shape, row["panel"], ceiling(row["m"])].append(scores)
    table = defaultdict(dict)
    for (shape, panel, limit), observations in groups.items():
        if seen[shape, panel] != expected[shape]:
            continue
        common = set.intersection(*(set(measurement) for measurement in observations))
        assert common, (shape, panel, limit)
        scores = {t: geometric_mean(o[t] for o in observations) for t in common}
        options = eligible(doc["tiles"], scores, shape[1], limit)
        if options:
            table[shape, panel][limit] = options
    return table


def select_panel(options):
    """Compare one persistent buffer across the full 20-point grid."""
    scores = {
        panel: [max(profile[ceiling(m)].values()) for m in MS]
        for panel, profile in options.items()
    }
    means = {p: geometric_mean(values) for p, values in scores.items()}
    best = max(means.values())
    # Keep the best mean within 0.5% and favor coverage of the 85% target.
    close = [p for p, value in means.items() if value >= best / 1.005]
    return max(close, key=lambda p: (sum(x >= 85 for x in scores[p]), means[p], p))


def choose(doc):
    meta = doc["meta"]
    assert meta["device"]["arch"].split(":")[0] == "gfx1151"
    assert meta["plan"] == plan_digest(doc["tiles"], doc["cases"])
    assert meta["kernel"] == digest(SOURCE.parent / "adaptive.py")
    assert meta["calibration"] == digest(RESULTS / "calibration.json")
    for field, name in (
        ("screen", "tune.py"),
        ("harness", "bench.py"),
        ("workload", "workload.py"),
        ("models", "models.json"),
        ("hashes", "hashes.json"),
    ):
        assert meta[field] == digest(RESULTS.parent / name), name
    assert all(
        len(sample) == meta["rounds"] * len(meta["seeds"])
        for row in doc["cases"]
        for sample in row["samples_us"].values()
    )
    table = candidates(doc)
    shapes = sorted({(c["n"], c["k"]) for c in CASES.values()})
    selected = {}

    for shape in shapes:
        possible = {
            p: s
            for (skey, p), s in table.items()
            if skey == shape and set(s) == set(CEILINGS)
        }
        assert possible, ("incomplete trial set", shape)
        best = select_panel(possible)
        selected[shape] = (best, possible[best])
    return select_schedules(selected)


def select_schedules(selected):
    """Prefer reusing one compiled kernel across nearby M buckets."""
    options = {}
    per_shape = Counter()
    per_limit = Counter()
    for shape, (_, rows) in selected.items():
        for limit, scores in rows.items():
            best = max(scores.values())
            floor = max(85.0, best / 1.005) if best >= 85 else best / 1.005
            near = {t: x for t, x in scores.items() if x >= floor}
            options[shape, limit] = near
            per_shape.update((shape, t) for t in near)
            per_limit.update((limit, t) for t in near)

    plans = {}
    for shape, (panel, _) in selected.items():
        ids = []
        for limit in CEILINGS:
            scores = options[shape, limit]
            winner = max(
                scores,
                key=lambda t: (per_shape[shape, t], per_limit[limit, t], scores[t], -t),
            )
            ids.append(winner)
        plans[shape] = (panel, ids)
    return plans


def expression(t):
    assert not t["dot"] and not t["grid_split"]
    assert t["wave_groups_n"] == 1
    assert t["left_cache_modifier"] == 0
    cache = t["right_cache_modifier"]
    assert cache in (0, 4, 5, 6, 7)
    assert t["tail_width"] == 1
    if t["operand_path"] == "registers":
        assert t["stage_k"] == 32 and t["prefetch"] == "none" and t["k_unroll"] == 1
        args = [str(t[k]) for k in ("block_m", "block_n", "split_k")]
        if cache:
            args.append(f"weight_cache={cache}")
        if t["accumulation_k"]:
            args.append(f"accumulation_k={t['accumulation_k']}")
        return "_registers(" + ", ".join(args) + ")"
    assert t["operand_path"] in ("shared", "a_registers")
    assert t["stagger_k"] in (0, t["stage_k"])
    args = [str(t[k]) for k in ("block_m", "block_n", "stage_k", "waves_m", "waves_n")]
    for name, value, default in [
        ("split", t["split_k"], 1),
        ("stages", t["lds_buffer_stages"], 1),
        ("overlap", t["overlap"], True),
        ("stagger", bool(t["stagger_k"]), False),
        ("group", t["group_m"], 1),
        ("mode", t["lds_mode"], "swizzle"),
        ("order", t["decode_order"], "even"),
        ("unroll", t["k_unroll"], 1),
        ("prefetch", t["prefetch"], "none"),
        ("operand_path", t["operand_path"], "shared"),
        ("weight_cache", cache, 0),
        ("accumulation_k", t["accumulation_k"], 0),
        ("edge", (t["edge_start"], t["edge_m"], t["edge_n"]), (0, 0, 0)),
    ]:
        if value != default:
            args.append(f"{name}={value!r}")
    return "_wmma(" + ", ".join(args) + ")"


def selected_timings(doc, choices):
    """Export tuning medians for the schedules actually selected across buckets."""
    rounds = doc["meta"]["rounds"]
    for r in sorted(doc["cases"], key=lambda r: (r["key"], r["m"])):
        key, m = r["key"], r["m"]
        c = CASES[key]
        n, k = c["n"], c["k"]
        panel, ids = choices[n, k]
        if panel != r["panel"]:
            continue
        tile = ids[CEILINGS.index(ceiling(m))]
        samples = r["samples_us"][str(tile)]
        us = median(samples)
        peak = roof(
            m, n, k, 1 if c["scalar"] else n, bandwidth=PEAK_BW, compute=PEAK_TF
        )
        row = {
            "key": key,
            "grid": "common" if m in MS else "extra",
            "m": m,
            "n": n,
            "k": k,
            "panel": panel,
            "schedule": doc["tiles"][tile]["name"],
            "median_us": us,
            "roof_us": r["roof_us"],
            "calibrated_pct": 100 * r["roof_us"] / us,
            "hardware_pct": 100 * peak / us,
        }
        for i, seed in enumerate(doc["meta"]["seeds"]):
            block = samples[i * rounds : (i + 1) * rounds]
            row[f"seed_{seed}_pct"] = 100 * r["roof_us"] / median(block)
        yield {k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()}


def render(doc, choices=None):
    if choices is None:
        choices = choose(doc)
    used = {i for _, ids in choices.values() for i in ids}
    tiles = doc["tiles"]
    ordered = sorted(
        used,
        key=lambda i: (
            tiles[i]["block_m"],
            tiles[i]["block_n"],
            tiles[i]["stage_k"],
            expression(tiles[i]),
        ),
    )
    index = {i: j for j, i in enumerate(ordered)}
    lines = [
        START.rstrip(),
        "# Generated by gfx1151/profiles.py from the archived finalists.",
        "# fmt: off",
        "_TILES = (",
    ]
    for i in ordered:
        lines.append(f"    {expression(tiles[i])},  # {index[i]}")
    lines.extend(
        [
            ")",
            "",
            f"_LIMITS = {CEILINGS!r}",
            "",
            "# N, K            panel    " + " ".join(f"{m:4}" for m in CEILINGS),
            "_PROFILES = {",
        ]
    )
    for shape, (panel, ids) in choices.items():
        cells = ",".join(f"{index[i]:4}" for i in ids)
        lines.append(f"    {str(shape) + ':':17} ({panel!r}, ({cells})),")
    lines.extend(["}", "# fmt: on"])
    return "\n".join(lines) + "\n" + END


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "archive", type=Path, nargs="?", default=RESULTS / "candidates.json.gz"
    )
    p.add_argument(
        "--write",
        action="store_true",
        help="Replace the generated section of the selector",
    )
    p.add_argument("--csv", type=Path, help="Export selected tuning timings")
    args = p.parse_args()
    doc = json.loads(gzip.decompress(args.archive.read_bytes()))
    template = SOURCE.read_text()
    before = template[: template.index(START)]
    after = template[template.index(END) + len(END) :]
    choices = choose(doc)
    output = before + render(doc, choices) + after
    if args.write:
        SOURCE.write_text(output)
    elif output != template:
        raise SystemExit("The archive and the selector differ")
    if args.csv:
        rows = list(selected_timings(doc, choices))
        with args.csv.open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(f"Verified {len(doc['cases'])} candidate sets")


if __name__ == "__main__":
    main()
