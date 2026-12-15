"""Summarize the matched graph trials and check the embedded course presets."""

import argparse
import csv
from dataclasses import asdict
from statistics import median

from sweep import HERE, REPO, ROWS, SHAPES, SOURCE, safe

STEPS = (1, 4, 5, 6, 7)


def read(step, projection, kind):
    with (HERE / f"{step:02d}_{projection}_{kind}.csv").open() as f:
        return list(csv.DictReader(f))


def winners(step, projection):
    binaries = {r["tag"]: r for r in read(step, projection, "isa")}
    trials = {}
    for source in range(4, step + 1) if step in (5, 6) else [step]:
        for r in read(source, projection, "times"):
            trials.setdefault((source, int(r["m"])), []).append(r)
    for m in ROWS:
        source = max(src for src, size in trials if size == m)
        rows = trials[source, m]
        if source != step:
            prev = {r["tag"]: r for r in read(source, projection, "isa")}
            assert all(binaries[r["tag"]]["isa"] == prev[r["tag"]]["isa"] for r in rows)
        assert all(safe(binaries[r["tag"]]) for r in rows)
        groups = {}
        for row in rows:
            if row["raw"]:
                groups.setdefault(row["tag"], []).append(row)
        assert all(
            [r["seed"] for r in g] == ["8209", "8311", "8419"] for g in groups.values()
        )
        control, *candidates = groups
        assert control.startswith("old") and candidates

        def time(tag, field, groups=groups):
            return median(float(r[field]) for r in groups[tag])

        metric = "raw" if step == 7 else "prepared"
        best = min(candidates, key=lambda t: time(t, metric))
        # Keep the existing binary for ties within one percent.
        same = next(
            (t for t in candidates if binaries[t]["isa"] == binaries[control]["isa"]),
            None,
        )
        if same and time(control, metric) <= 1.01 * time(best, metric):
            best = same
        result = {
            "lesson": step,
            "projection": projection,
            "m": m,
            "timed_lesson": source,
            "baseline": control,
            "selected": best,
            "bits": binaries[best]["bits"],
            "vgpr": binaries[best]["vgpr_count"],
            "same_isa": int(best == same),
        }
        for field in ("prepared", "raw"):
            old, new = time(control, field), time(best, field)
            result.update(
                {
                    f"before_{field}": old,
                    field: new,
                    f"{field}_saving_pct": round((1 - new / old) * 100, 2),
                }
            )
        yield result, binaries[best]


def verify(step, projection, selected):
    import runpy

    root = (REPO / SOURCE).parent
    n, k = SHAPES[projection]
    for script in ("practice", "solution"):
        module = runpy.run_path(str(next(root.glob(f"{step:02d}-*/{script}.py"))))
        for row, binary in selected:
            preset = module["PRESETS"][row["m"], n, k]
            assert all(str(v) == binary[key] for key, v in asdict(preset).items()), (
                step,
                projection,
                row,
                preset,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rows = []
    for step in STEPS:
        for projection in SHAPES:
            selected = list(winners(step, projection))
            if args.check:
                verify(step, projection, selected)
            rows.extend(row for row, _ in selected)
    with (HERE / "summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "schedules")


if __name__ == "__main__":
    main()
