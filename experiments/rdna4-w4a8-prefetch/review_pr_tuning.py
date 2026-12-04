"""Summarize live tuning checkpoints and export verified winners from all 88 shapes."""

import argparse
import gzip
import json
import math
import os
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from tune_pr_shapes import M_ORDER, PROJECTIONS, SHARDS, atomic_json


def read_trials(path):
    if not path.exists():
        return []
    with path.open("rb") as stream:
        return [json.loads(line) for line in stream if line.endswith(b"\n")]


def expected():
    for proj in PROJECTIONS:
        ms = (
            M_ORDER
            if proj.startswith("mlp_")
            else [m for m in M_ORDER if m not in (513, 768)]
        )
        for m in ms:
            yield proj, m


def comparisons(cases, field):
    # Change a single axis at a time, then give each shape one vote regardless
    # of how many related configurations the adaptive search sampled there.
    per_shape = defaultdict(lambda: defaultdict(list))
    for shape, trials in cases.items():
        by_rest = defaultdict(dict)
        for i, row in trials.items():
            config = json.loads(i)
            if field not in config:
                continue  # Earlier lessons may lack this tuning parameter.
            value = config.pop(field)
            if field == "b_lds_layout" and config["right_in_registers"]:
                continue
            by_rest[json.dumps(config, sort_keys=True)][value] = row
        for values in by_rest.values():
            for a in sorted(values):
                for b in sorted(values):
                    if b <= a:
                        continue
                    old, new = values[a], values[b]
                    per_shape[a, b][shape].append(
                        (
                            new["score_us"] / old["score_us"],
                            statistics.median(new["hot_us"])
                            / statistics.median(old["hot_us"]),
                            statistics.median(new["evicted_us"])
                            / statistics.median(old["evicted_us"]),
                        )
                    )
    out = []
    for (a, b), shapes in per_shape.items():
        vals = [
            tuple(statistics.median(col) for col in zip(*samples, strict=True))
            for samples in shapes.values()
        ]
        out.append(
            {
                "field": field,
                "from": a,
                "to": b,
                "shapes": len(vals),
                "pairs": sum(map(len, shapes.values())),
                "median_score_ratio": statistics.median(v[0] for v in vals),
                "min_score_ratio": min(v[0] for v in vals),
                "max_score_ratio": max(v[0] for v in vals),
                "both_regimes_improved_2pct": sum(max(v[1:]) < 0.98 for v in vals),
                "both_regimes_regressed_2pct": sum(min(v[1:]) > 1.02 for v in vals),
            }
        )
    return sorted(out, key=lambda r: (-r["shapes"], str(r["from"]), str(r["to"])))


def review(run_dir, projection=None, m_min=1, m_max=8192):
    cases = {}
    winners = {}
    statuses = Counter()
    phases = Counter()
    boards = []
    shapes = [
        (name, m)
        for name, m in expected()
        if (projection is None or name == projection) and m_min <= m <= m_max
    ]
    for shard in (0, 1):
        done = 0
        challenged = 0
        active = []
        for name, m in shapes:
            if name not in SHARDS[shard]:
                continue
            d = run_dir / name / str(m)
            if not d.is_dir():
                continue
            screen = {}
            for r in read_trials(d / "trials.jsonl"):
                statuses[r["row"]["status"]] += 1
                phases[r["phase"]] += 1
                if (
                    r["phase"] in ("strategy", "refine", "refine2", "challenge")
                    and r["row"]["status"] == "ok"
                ):
                    screen[r["id"]] = r["row"]
            cases[name, m] = screen
            p = d / "winner.json"
            if p.exists():
                winners[name, m] = json.loads(p.read_text())
                done += 1
                challenged += (
                    winners[name, m].get("confirmation_phase") == "challenge-confirm"
                )
            else:
                active.append({"projection": name, "m": m, "passing": len(screen)})
        boards.append(
            {
                "shard": shard,
                "complete": done,
                "challenged": challenged,
                "unfinished_started": active,
            }
        )
    speeds = [
        w["incumbent"]["score_us"] / w["score_us"]
        for w in winners.values()
        if w["incumbent"]
    ]
    info = {
        "boards": boards,
        "completed": len(winners),
        "shapes": len(shapes),
        "status": dict(statuses),
        "phases": dict(phases),
        "geomean_vs_incumbent": statistics.geometric_mean(speeds) if speeds else None,
        "matched_axes": [
            row
            for field in (
                "panel_waves",
                "left_in_registers",
                "right_in_registers",
                "group_tile_m",
                "group_tile_n",
                "waves_per_group_m",
                "waves_per_group_n",
                "wave_groups_m",
                "wave_groups_n",
                "b_lds_layout",
                "lds_buffers",
                "split_k",
                "stage_k",
                "k_unroll",
                "traversal_group_m",
                "left_cache_modifier",
                "right_cache_modifier",
            )
            for row in comparisons(cases, field)
        ],
    }
    return info, winners


def validate_winner(winner, identity, trials):
    m, n, _ = winner["shape"]
    check = winner["verification"]
    if (
        check["checked_values"] != m * n
        or check["seed"] != 20261204
        or not 0 <= check["relative_rms"] <= 0.005
        or not 0 <= check["max_error_to_tolerance"] <= 1
    ):
        raise ValueError(f"Incomplete full-output verification for {winner['shape']}")

    prefix = winner.get("confirmation_phase", "confirm")
    phases = {f"{prefix}-197", f"{prefix}-20261204"}
    failed_verification = (
        "full_reference" if prefix == "confirm" else "challenge-full_reference"
    )
    by_config = defaultdict(dict)
    rejected = set()
    for event in trials:
        phase, row, cfg = event["phase"], event["row"], event["id"]
        if phase in {"native_failure", failed_verification}:
            rejected.add(cfg)
        if phase in phases and row["status"] == "ok":
            by_config[cfg][phase] = row

    scores = {}
    for cfg, runs in by_config.items():
        if cfg in rejected or runs.keys() != phases:
            continue
        medians = []
        for regime in ("hot_us", "evicted_us"):
            samples = [run[regime] for run in runs.values()]
            if any(len(s) != identity["confirm_rounds"] for s in samples):
                raise ValueError(
                    f"Missing {regime} confirmations for {winner['shape']}"
                )
            times = [t for sample in samples for t in sample]
            if not all(math.isfinite(t) and t > 0 for t in times):
                raise ValueError(f"Invalid {regime} timing for {winner['shape']}")
            medians.append(statistics.median(times))
        hot, cold = medians
        scores[cfg] = (hot, cold, math.sqrt(hot * cold))

    key = json.dumps(winner["config"], sort_keys=True, separators=(",", ":"))
    if (
        key not in scores
        or len(scores) != winner["confirmed"]
        or scores[key][2] != min(v[2] for v in scores.values())
        or scores[key] != tuple(winner[k] for k in ("hot_us", "evicted_us", "score_us"))
    ):
        raise ValueError(
            f"Winner disagrees with confirmation samples for {winner['shape']}"
        )


def export(run_dir, directory, info, winners):
    if set(winners) != set(expected()):
        raise ValueError(
            "Export requires an independently verified winner for every PR shape"
        )
    if len({w.get("confirmation_phase", "confirm") for w in winners.values()}) > 1:
        raise ValueError("Finish the challenger pass on all shapes before exporting")
    directory.mkdir(exist_ok=True, parents=True)
    rows = []
    common = None
    weight_sets = {}
    archive = directory / "trials.jsonl.gz"
    tmp = archive.with_suffix(f".{os.getpid()}.tmp")
    try:
        with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=6) as stream:
            for (name, m), winner in sorted(winners.items()):
                d = run_dir / name / str(m)
                identity = json.loads((d / "identity.json").read_text())
                provenance = {
                    k: identity[k]
                    for k in (
                        "arch",
                        "device",
                        "cu_count",
                        "torch",
                        "hip",
                        "flydsl",
                        "pr_head",
                        "source_sha256",
                        "measurement_sha256",
                        "search_sha256",
                        "screen_rounds",
                        "confirm_rounds",
                        "explore",
                        "refine",
                        "finalists",
                    )
                }
                provenance["challenge_protocol"] = winner.get("challenge_protocol")
                if common is None:
                    common = provenance
                if (
                    provenance != common
                    or weight_sets.setdefault(name, identity["weights"])
                    != identity["weights"]
                ):
                    raise ValueError(
                        f"Mixed software, hardware, weights or search settings in {d}"
                    )
                if (
                    identity["projection"] != name
                    or identity["shape"] != winner["shape"]
                ):
                    raise ValueError(f"Winner and input identity disagree in {d}")
                trials = read_trials(d / "trials.jsonl")
                if tuple(winner["shape"]) != (m, *PROJECTIONS[name]):
                    raise ValueError(f"Shape mismatch in {d}")
                validate_winner(winner, identity, trials)
                for r in trials:
                    stream.write(
                        json.dumps(
                            {"projection": name, "m": m, **r}, separators=(",", ":")
                        )
                        + "\n"
                    )
                rows.append({**winner, "identity": identity})
        tmp.replace(archive)
    finally:
        tmp.unlink(missing_ok=True)
    atomic_json(directory / "winners.json", rows)
    atomic_json(directory / "search-summary.json", info)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--export", type=Path)
    p.add_argument("--projection", choices=PROJECTIONS)
    p.add_argument("--m-min", type=int, default=1)
    p.add_argument("--m-max", type=int, default=8192)
    args = p.parse_args()
    if args.m_min < 1 or args.m_max < args.m_min:
        p.error("expected 1 <= --m-min <= --m-max")
    info, winners = review(args.run_dir, args.projection, args.m_min, args.m_max)
    if args.output:
        atomic_json(args.output, info)
    if args.export:
        export(args.run_dir, args.export, info, winners)
    print(json.dumps({k: v for k, v in info.items() if k != "matched_axes"}, indent=2))
    for row in info["matched_axes"]:
        if row["shapes"] >= 5 and (
            row["both_regimes_regressed_2pct"] == row["shapes"]
            or row["both_regimes_improved_2pct"] == row["shapes"]
        ):
            print("Consistent matched observations", json.dumps(row))


if __name__ == "__main__":
    main()
