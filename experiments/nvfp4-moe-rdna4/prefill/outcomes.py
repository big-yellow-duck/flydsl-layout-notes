"""Summarize held-out layouts and the independent full-layer comparisons."""

import argparse
import csv
from pathlib import Path
from statistics import median

from records import materialize
from tune import rows

HERE = Path(__file__).resolve().parent


def col(value):
    return "" if value is None else f"{value:.6f}"


def layouts(study, record):
    # Each address swap has equal weight. Do not count two placements
    # as two different cases or mix the fresh and resident intervals.
    points = record["locations"]
    comp = [p["paired"] for p in points]
    gains = [c["saved_pct"] for c in comp]
    fresh = [p for p in points if "fresh_us" in p]
    calls = [p["break_even_calls"] for p in fresh]
    convert = [median(p["fresh_us"]["convert"]) for p in fresh]
    total = [p["fresh_paired"]["saved_pct"] for p in fresh]
    return {
        "study": study,
        "model": record["model"],
        "m": record["m"],
        "seed": record["seed"],
        "pairs": sum(p["rounds"] for p in comp),
        "row_us": col(median(c["old_us"] for c in comp)),
        "resident_us": col(median(c["new_us"] for c in comp)),
        "saved_pct": col(median(gains)),
        "min_saved_pct": col(min(gains)),
        "both_placements": int(record["win"]),
        "every_capture": int(record["capture_win"]),
        "convert_us": col(median(convert) if convert else None),
        "fresh_saved_pct": col(median(total) if total else None),
        "fresh_win": int(all(p["fresh_paired"]["both_halves"] for p in fresh))
        if fresh
        else "",
        "calls_to_recover_at_both_addresses": max(calls)
        if calls and all(calls)
        else "",
    }


def passed(v):
    single = v.get("single_control", {})
    return (
        v["paired"]["confirmed"]
        and v.get("schedule_control", {}).get("both_halves", True)
        and single.get("both_halves", True)
        and all(c["pass"] for c in single.get("by_capture", ()))
    )


def packets(record):
    """Compare the fastest resident packet with both of its controls."""
    from lane_packets import description

    candidates = [
        (i, t)
        for i, t in enumerate(record["runs"])
        if t.get("kind") == "prepared" and "us" in t
    ]
    index, best = min(candidates, key=lambda pair: pair[1]["paired"]["new_us"])
    gate, down = map(description, best["plan"][:2])
    tag = gate or down
    p = best["paired"]
    raw = best.get("same_tile", {})
    return {
        "model": record["model"],
        "m": record["m"],
        "seed": record["seed"],
        "prepared_trials": len(candidates),
        "same_tile_controls": sum("same_tile" in t for _, t in candidates),
        "run_index": index,
        "projection": "gate" if gate else "down",
        "panel_height": 4 << (tag & 15),
        "scale_panel": int(bool(tag & 64)),
        "rounds": p["rounds"],
        "incumbent_us": col(p["old_us"]),
        "same_tile_us": col(raw.get("old_us")),
        "prepared_us": col(p["new_us"]),
        "saved_vs_same_tile_pct": col(raw.get("saved_pct")),
        "beats_same_tile": int(raw["both_halves"]) if raw else "",
        "saved_vs_incumbent_pct": col(p["saved_pct"]),
        "beats_incumbent": int(p["both_halves"]),
    }


def comparison(study, record):
    # Name the fastest confirmed candidate, or the fastest rejected
    # candidate if the incumbent won. Exclude schedule-only controls.
    trials = [
        (i, r)
        for i, r in enumerate(record["runs"])
        if r["kind"] != "schedule" and "paired" in r
    ]
    if not trials:
        return None
    i, trial = min(trials, key=lambda e: (not passed(e[1]), e[1]["paired"]["new_us"]))
    p = trial["paired"]
    schedule = trial.get("schedule_control", {})
    return {
        "study": study,
        "model": record["model"],
        "m": record["m"],
        "seed": record["seed"],
        "alternatives": len(trials),
        "run_index": i,
        "change": trial["kind"],
        "current_us": col(p["old_us"]),
        "candidate_us": col(p["new_us"]),
        "saved_pct": col(p["saved_pct"]),
        "wins": p["wins"],
        "rounds": p["rounds"],
        "min_capture_pct": col(min(t["saved_pct"] for t in p["by_capture"])),
        "schedule_control_pct": col(schedule.get("saved_pct")),
        "single_control_pct": col(trial.get("single_control", {}).get("saved_pct")),
        "confirmed": int(passed(trial)),
    }


def save(folder, name, table):
    if folder is not None:
        with (folder / name).open("w", newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Directory for the CSV files")
    args = parser.parse_args()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
    layers, weights = [], []
    with materialize(HERE / "results") as (paths, _):
        for name, path in sorted(paths.items()):
            if not name.endswith("-check") and name not in (
                "locked",
                "panel-reference",
                "bytes",
                "contiguous",
                "prepared",
                "isolated",
                "packets-layer",
            ):
                continue
            data = rows(path)
            next(data)
            if name == "packets-layer":
                choices = [packets(r) for r in data]
                save(args.out, "packets.csv", choices)
                print(
                    name,
                    "faster than incumbent",
                    sum(r["beats_incumbent"] for r in choices),
                    "of",
                    len(choices),
                )
                continue
            if name.endswith("-check"):
                choices = [c for r in data if (c := comparison(name, r))]
                layers.extend(choices)
                print(
                    name,
                    "confirmed",
                    sum(c["confirmed"] for c in choices),
                    "of",
                    len(choices),
                )
                continue
            choices = [layouts(name, r) for r in data]
            weights.extend(choices)
            for low, high in ((1, 16), (32, 128), (256, 8192)):
                pool = [c for c in choices if low <= c["m"] <= high]
                if not pool:
                    continue
                wins = sum(c["both_placements"] and c["every_capture"] for c in pool)
                fresh = [c["fresh_win"] for c in pool if c["fresh_win"] != ""]
                typical = median(float(c["saved_pct"]) for c in pool)
                print(
                    name,
                    f"M={low}..{high}",
                    f"{wins}/{len(pool)}",
                    f"resident {typical:+.3f}%",
                    f"fresh {sum(fresh)}/{len(fresh)}" if fresh else "",
                )
    save(args.out, "layouts.csv", weights)
    save(args.out, "comparisons.csv", layers)


if __name__ == "__main__":
    main()
