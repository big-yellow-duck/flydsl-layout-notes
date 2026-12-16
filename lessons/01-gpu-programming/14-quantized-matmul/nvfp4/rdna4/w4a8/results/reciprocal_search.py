"""Check the narrow WMMA search, repeated graphs and wide M=64 cost estimates."""

import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median

HERE = Path(__file__).resolve().parent
BASE = HERE / "gfx1201-vllm-reciprocal"


def ratio(after, before):
    assert min(after) > 0 and min(before) > 0
    return median(x / y for x, y in zip(after, before, strict=True))


def check_resources(record):
    assert record.get("ok", True)
    for key in (
        "sgpr_spill_count",
        "vgpr_spill_count",
        "scratch_ops",
        "private_segment_fixed_size",
    ):
        assert record[key] == 0


def candidates(tag, run):
    builds = {r["i"]: r for r in run["isa"]}
    assert len(builds) == len(run["isa"])
    for record in builds.values():
        check_resources(record)
        if "activation" in record:
            check_resources(record["activation"])
    results = defaultdict(list)
    control = None
    for r in run["rows"]:
        assert len(r["times"]) == 11
        if r["i"] == -1:
            control = r
            continue
        assert control is not None
        assert all(control[k] == r[k] for k in ("gpu", "m", "n", "k"))
        build = builds[r["i"]]
        # Standalone converters are compiled once for a given K and use N=0.
        n = 0 if r.get("columns") == 0 else r["n"]
        assert (n, r["k"]) == (build["n"], build["k"])
        for field in ("width", "columns", "v", "config"):
            if field in r:
                assert r[field] == build[field]
        cohort = (
            ("through 640" if r["n"] <= 640 else "above 640")
            if tag.startswith("n")
            else ""
        )
        results[build["v"], cohort].append(ratio(r["times"], control["times"]))
    for (variant, cohort), values in sorted(results.items()):
        print(
            tag,
            variant,
            cohort,
            f"{sum(t < 1 for t in values)}/{len(values)} faster, {geometric_mean(values) - 1:+.2%}",
        )
    return sum(map(len, results.values()))


def trials(rows, changed):
    by_shape = defaultdict(dict)
    for r in rows:
        assert len(r["after_layer"]) == 13
        assert r["relative_l2"]["after"] == r["relative_l2"]["previous"] < 0.005
        trials = by_shape[r["m"], r["n"], r["k"]]
        key = r["gpu"], r["reverse"]
        assert key not in trials
        trials[key] = ratio(r["after_layer"], r["previous_layer"])
    assert set(by_shape) == changed and len(changed) == 18
    for runs in by_shape.values():
        assert set(runs) == {(i, order) for i in (0, 1) for order in (False, True)}
    for width in (96, 576):
        groups = [runs.values() for (_, n, _), runs in by_shape.items() if n == width]
        values = [t for g in groups for t in g]
        print(
            f"N={width}  {sum(t < 1 for t in values)}/{len(values)} trials faster, "
            f"{sum(median(g) < 1 for g in groups)}/{len(groups)} shapes faster, "
            f"{geometric_mean(values) - 1:+.2%}, {min(values) - 1:+.3%} to {max(values) - 1:+.3%}"
        )


def main():
    search = json.loads(
        gzip.decompress(BASE.with_name(BASE.name + "-search.json.gz").read_bytes())
    )
    total = sum(candidates(key, run) for key, run in search.items() if "isa" in run)
    assert total == 2223
    with BASE.with_suffix(".csv").open() as f:
        catalog = list(csv.DictReader(f))
    for tag, version in (("41", "0.4.1"), ("13", "0.5.5")):
        print("FlyDSL", version)
        rows = {
            (int(r["m"]), int(r["n"]), int(r["k"])): r
            for r in catalog
            if r["flydsl"] == version
        }
        assert len(rows) == 399
        trials(
            search["balanced" + tag],
            {key for key, r in rows.items() if r["changed"] == "True"},
        )
        wide = {key for key in rows if key[0] == 64 and key[1] > 1024}
        costs = search["cost" + tag]
        assert len(costs) == len(wide) == 17
        misses = 0
        for r in costs:
            key = r["m"], r["n"], r["k"]
            wide.remove(key)
            assert all(len(t) == 13 and min(t) > 0 for t in r["times"].values())
            misses += float(rows[key]["us_to_85_fused"]) > median(r["times"]["convert"])
        print(
            f"M=64  {misses}/{len(costs)} wide projections need to save more than conversion time"
        )


if __name__ == "__main__":
    main()
