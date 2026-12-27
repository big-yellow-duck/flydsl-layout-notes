"""Audit the paired experiment and derive per-layer latency and roof fractions."""

import argparse
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import median

from counters import summarize
from report import HERE, analyze, calibration

RESULTS = HERE / "results"
GRID = ("primary", "holdout", "biased")
CHECKS = (*GRID, "recorded", "edge_uniform", "edge_biased")
CHECKPOINTS = ("Qwen3", "Inkling")


def read(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def pack(folder):
    measurements = {}
    for name in (*CHECKS, *CHECKPOINTS):
        with (folder / (name + ".jsonl")).open() as f:
            head, *rows = map(json.loads, f)
        measurements[name] = {"header": head, "cases": rows}
    return measurements


def compress(path, value):
    path.write_bytes(
        gzip.compress(json.dumps(value, separators=(",", ":")).encode(), mtime=0)
    )


def save_csv(path, cases):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cases[0].keys(), lineterminator="\n")
        writer.writeheader()
        for row in cases:
            writer.writerow(
                {k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()}
            )


def label(config):
    name = config["schedule"]
    if name in ("LONG", "MIXED"):
        height = config["gate_rows"] if name == "LONG" else config["rows"]
        return name + f" {height}" + ("+48" if config.get("wave_tail") else "")
    if config["gate_dot"]:
        steps = str(config["gate_dot"][0])
        if config["down_dot"]:
            steps += "/" + str(config["down_dot"][0])
        return name + " K16×" + steps
    return name


def totals(hist, config):
    """Predict the GPU queue sizes from the actual routing histogram."""
    mode = config["schedule"]
    active = [n for n in hist if n]
    rows = config["rows"]
    r = sum(active)
    if mode in ("DIRECT", "STRIPS"):
        return None
    if mode == "MIXED":
        light = sum(n <= 4 for n in active)
        return [sum(math.ceil(n / rows) for n in active if n > 4), r, light]
    tiles = sum(math.ceil(n / rows) for n in active)
    if mode == "MEDIUM":
        return [tiles, r]
    gates = sum(math.ceil(n / config["gate_rows"]) for n in active)
    if mode == "BATCHED":
        return [tiles, r, gates]
    assert mode == "LONG"
    short = sum(0 < n % rows <= 32 for n in active)
    if config.get("wave_tail"):
        tail = sum(0 < n % config["gate_rows"] <= 48 for n in active)
        return [tiles - short, r, gates - tail, short, tail]
    return [tiles - short, r, gates, short]


def latency(row, count):
    a, b = row["us"]["before"], row["us"]["after"]
    assert len(a) == len(b) == count
    assert min(*a, *b) > 0 and all(map(math.isfinite, a + b))
    paired = sorted(100 * (1 - y / x) for x, y in zip(a, b))
    # Distribution-free interval for the median paired latency change.
    # Consecutive samples may be correlated. Use this as a stability check.
    tail = 0
    rank = 0
    while tail + math.comb(count, rank) <= 0.025 * 2**count:
        tail += math.comb(count, rank)
        rank += 1
    c, d = row["layouts"]["before"], row["layouts"]["after"]
    return {
        "changed": c != d,
        "before": label(c),
        "after": label(d),
        "before_us": median(a),
        "after_us": median(b),
        "saved_us": median(a) - median(b),
        "saving_pct": 100 * (1 - median(b) / median(a)),
        "paired_median_pct": median(paired),
        "paired_low_pct": paired[rank],
        "paired_high_pct": paired[-rank - 1],
        "pair_wins": sum(v > 0 for v in paired),
        "pairs": count,
    }


def validate(measurements):
    stock, *grid = map(json.loads, (HERE / "samples.jsonl").read_text().splitlines())
    environment = {k: v for k, v in stock.items() if k != "files"}
    limits = calibration(environment)
    target = measurements["primary"]["header"]["files"]
    assert target["before"] == stock["files"] and target["before"] != target["after"]
    primary = {(case["model"], case["m"]): case for case in grid}
    assert len(primary) == 70
    seen = {}
    rows, real = [], []
    for suite in (*CHECKS, *CHECKPOINTS):
        header = measurements[suite]["header"]
        cases = measurements[suite]["cases"]
        assert (
            cases and header["files"] == target and header["environment"] == environment
        )
        if suite in GRID:
            assert [(c["model"], c["m"]) for c in cases] == list(primary)
        if suite in CHECKPOINTS:
            assert header["model"] == suite
        else:
            assert header["suite"] == suite
            assert len({c["case"] for c in cases}) == len(cases)
        for c in cases:
            m = c["m"]
            timing = latency(c, header["rounds"])
            if suite in CHECKPOINTS:
                layers = 48 if suite == "Qwen3" else 44
                assert (
                    len(c["relative_l2"])
                    == len(c["histograms"])
                    == c["layers"]
                    == layers
                )
                assert max(c["relative_l2"]) == c["relative_l2_max"] < 0.01
                assert all(
                    len(hist) == c["shape"][2] and sum(hist) == m * c["shape"][3]
                    for hist in c["histograms"]
                )
                real.append(
                    dict(
                        model=suite,
                        m=m,
                        layers=layers,
                        **timing,
                        l2_max=c["relative_l2_max"],
                        before_token=c["previous_token"],
                        after_token=c["greedy_token"],
                    )
                )
                continue
            key = (c["model"], m)
            assert c["layouts"] == seen.setdefault(key, c["layouts"])
            if suite == "primary":
                old = primary[key]
                assert c["schedules"]["before"] == old["schedule"]
                for k in ("counts", "shape", "seed", "copies"):
                    assert old[k] == c[k]
            if suite == "recorded":
                assert len(c["trace"]) == 64
            metrics = {}
            for tag, config in c["layouts"].items():
                assert config["schedule"] == c["schedules"][tag]
                assert totals(c["counts"], config) == c["totals"].get(tag), (key, tag)
                metrics[tag] = analyze(
                    dict(
                        c, layout=config, schedule=config["schedule"], us=c["us"][tag]
                    ),
                    *limits,
                )
            a, b = metrics["before"], metrics["after"]
            l2 = c["relative_l2"]["after"]
            assert len(c["max_abs"]["after"]) == (5 if header["stress"] else 2)
            if header["stress"]:
                assert len(l2) == 5 and max(l2) < 0.001
            rows.append(
                dict(
                    suite=suite,
                    case=c["case"],
                    model=c["model"],
                    m=m,
                    active=b["active"],
                    peak_routes=b["max_routes"],
                    **timing,
                    ideal_bytes=b["ideal_bytes"],
                    before_roof_us=a["roof_us"],
                    after_roof_us=b["roof_us"],
                    before_roof_pct=a["roof_pct"],
                    after_roof_pct=b["roof_pct"],
                    before_tflops=a["useful_tflops"],
                    after_tflops=b["useful_tflops"],
                    after_limit=b["ideal_limit"],
                    after_fill_pct=b["math_fill_pct"],
                    max_abs=max(c["max_abs"]["after"]),
                    max_rel_l2=max(l2) if l2 else "",
                )
            )

    def boundary_set(suite):
        return {(r["model"], r["m"]) for r in rows if r["suite"] == suite}

    assert boundary_set("edge_biased") == boundary_set("edge_uniform")
    return rows, real


def report(name, rows):
    changed = [r for r in rows if r["changed"]]
    assert changed
    pct = [r["saving_pct"] for r in changed]
    aggregate = (
        100 * sum(r["saved_us"] for r in changed) / sum(r["before_us"] for r in changed)
    )
    print(
        name,
        len(rows),
        "total,",
        len(changed),
        "changed,",
        sum(v > 0 for v in pct),
        "faster,",
        f"{median(pct):.2f}% median, {min(pct):.2f} to {max(pct):.2f}%, {aggregate:.2f}% weighted",
        sum(r["pair_wins"] for r in changed),
        "/",
        sum(r["pairs"] for r in changed),
        "wins",
    )


def stages(profiles, primary):
    # Compare the actual baseline choice with the unforced tuned launch.
    # Counter medians are per dispatch. Keep the graph timing independent.
    for row in primary:
        model, m = row["model"], row["m"]
        section = {}
        for tag, source, variant in (
            ("before", "screen", row["before"].split()[0]),
            ("after", "tuned", "auto"),
        ):
            kernels = [
                r
                for r in profiles[source]
                if (r["model"], r["m"], r["variant"]) == (model, m, variant)
            ]
            assert kernels and kernels[-1]["stage"] == "reduce"
            assert row[tag].split()[0] == kernels[0]["schedule"]

            def choose(*names, samples=kernels):
                return [r for r in samples if r["stage"] in names]

            section[tag] = {
                "gate": choose("gate", "light", "short_gate"),
                "down": choose("down", "tail"),
                "reduce": choose("reduce"),
                "setup": choose(
                    "palette", "schedule", "count", "clear", "index", "scatter"
                ),
                "all": kernels,
            }
            assert sum(len(v) for k, v in section[tag].items() if k != "all") == len(
                kernels
            )
        for part in section["before"]:
            values = {"model": model, "m": m, "stage": part}
            for tag in section:
                kernels = section[tag][part]
                values[tag] = row[tag]
                for field in ("read_mb", "write_mb", "waves", "instructions"):
                    values[tag + "_" + field] = sum(k[field] for k in kernels)
                for field in ("vgprs", "lds", "scratch"):
                    values[tag + "_max_" + field] = max(k[field] for k in kernels)
            yield values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pack", type=Path, help="Directory of raw verification JSONL files"
    )
    args = parser.parse_args()
    path = RESULTS / "validation.json.gz"
    measurements = pack(args.pack) if args.pack else read(path)
    rows, real = validate(measurements)
    profiles = {}
    for name, key in (("screen", "before"), ("tuned", "after")):
        raw = read(RESULTS / (name + "-counters.json.gz"))
        assert raw["files"] == measurements["primary"]["header"]["files"][key]
        profiles[name] = summarize(raw)
    if args.pack:
        compress(path, measurements)
    for key, table in profiles.items():
        save_csv(RESULTS / (key + "-counters.csv"), table)
    primary = [r for r in rows if r["suite"] == "primary"]
    save_csv(RESULTS / "primary.csv", primary)
    save_csv(RESULTS / "stages.csv", list(stages(profiles, primary)))
    save_csv(RESULTS / "validation.csv", [r for r in rows if r["suite"] != "primary"])
    save_csv(RESULTS / "checkpoints.csv", real)
    for suite in CHECKS:
        report(suite, [r for r in rows if r["suite"] == suite])
    for model in CHECKPOINTS:
        report(model, [r for r in real if r["model"] == model])


if __name__ == "__main__":
    main()
