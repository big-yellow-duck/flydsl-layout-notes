"""Audit the recorded routes, source hashes, paired samples and graph replays on CPU."""

import argparse
import csv
import gzip
import hashlib
import io
import itertools
import json
import math
import random
import tarfile
import zipfile
from collections import Counter
from pathlib import Path
from statistics import geometric_mean, median

import numpy as np
from controls import CONTROLS, control
from sample import participating_workers
from worker_probe import check as check_workers

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
TRACK = HERE.parents[2] / "lessons/01-gpu-programming/15-bf16-moe/expert-ownership"
RANKS = TRACK / "07-route-ranks/solution.py"
COUNTED = TRACK / "08-counted-decode/solution.py"
GRID = HERE.parent / "08-fused-grid-stride/solution.py"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load(name):
    with gzip.open(RESULTS / (name + ".json.gz")) as file:
        return json.load(file)


def sources(report):
    for tag, source in report["sources"].items():
        name = tag.split(":")[0]
        if name == "triton":
            assert "triton" in source and "vllm" in source
            continue
        if name in CONTROLS:
            data = control(name, COUNTED, RANKS).encode()
        else:
            data = {"07": RANKS, "solution": COUNTED, "grid": GRID}[name].read_bytes()
        assert digest(data) == source["sha256"], tag


def check_routes():
    fixtures, seen, used = {}, set(), set()
    with zipfile.ZipFile(HERE / "fixtures.zip") as archive:
        for member in archive.namelist():
            if not member.endswith("/manifest.csv"):
                continue
            cohort = member.split("/")[0]
            fixtures[cohort] = rows = {}
            for r in csv.DictReader(io.StringIO(archive.read(member).decode())):
                key = r["tag"], int(r["step"]), int(r["layer"])
                assert key not in seen
                seen.add(key)
                if key[0] == "full-queue-1":
                    used.add(key[1])
                raw = archive.read(f"{cohort}/{r['case']}.npz")
                with np.load(io.BytesIO(raw)) as data:
                    ids, weights = data["topk_ids"], data["topk_weights"]
                m = int(r["m"])
                assert ids.shape == weights.shape == (m, 8)
                assert ids.dtype == np.int32 and weights.dtype == np.float32
                assert np.allclose(weights.sum(axis=1), 1)
                assert (np.diff(np.sort(ids, axis=1), axis=1) > 0).all()
                counts = np.bincount(ids.ravel(), minlength=256)
                assert len(counts) == 256
                assert np.count_nonzero(counts) == int(r["active"])
                assert counts.max() == int(r["peak"])
                block = 1 if m == 1 else 8 if m <= 16 else 16
                rows[r["case"]] = {
                    "m": m,
                    "tag": key[0],
                    "step": key[1],
                    "layer": key[2],
                    "active": int(r["active"]),
                    "peak": int(r["peak"]),
                    "rows": block,
                    "batches": int(((counts + block - 1) // block).sum()),
                    "route_sha256": digest(raw),
                }
    assert len(seen) == 502
    audit = fixtures["audit"].values()
    assert len(audit) == len({r["m"] for r in audit}) == 80
    assert {r["m"] for r in audit if r["m"] <= 64} == set(range(1, 65))
    other_steps = {
        r["step"]
        for name, calls in fixtures.items()
        if name != "audit"
        for r in calls.values()
        if r["tag"] == "full-queue-1"
    }
    assert not other_steps.intersection(r["step"] for r in audit)
    a, b = (
        {r["step"] for r in fixtures[g].values()} for g in ("validation", "replication")
    )
    assert len(a) == 120 and len(b) == 80 and not a & b
    for g, n in (
        ("validation", 3),
        ("replication", 2),
        ("confirmation", 1),
        ("audit", 2),
    ):
        assert np.all(
            np.bincount([r["layer"] for r in fixtures[g].values()], minlength=40) == n
        )
    live = Counter()
    peaks = Counter()
    active = Counter()
    with (RESULTS / "histogram.csv").open() as f:
        for row in csv.DictReader(f):
            m, b, workers, n = (
                int(row[k]) for k in ("m", "batches", "workers", "calls")
            )
            assert 1 <= m <= 128 and n > 0
            assert workers == (math.ceil(b / 2) + 6 if 141 <= b <= 184 else b)
            peak = int(row["busiest_batches"])
            block = 1 if m == 1 else 8 if m <= 16 else 16
            assert 1 <= peak <= math.ceil(m / block) <= 8
            distinct = int(row["active_experts"])
            assert 8 <= distinct <= min(b, 256)
            active[m, b, peak, distinct] += n
            peaks[m, b, peak] += n
            live[m, b] += n
    observed = Counter(
        (r["m"], r["batches"], math.ceil(r["peak"] / r["rows"]), r["active"])
        for cases in fixtures.values()
        for r in cases.values()
        if r["tag"] == "full-queue-1"
    )
    assert observed <= active
    # The synthetic same-eight stress case needs exactly eight active experts.
    assert sum(n for (m, _), n in live.items() if m > 1) == 256720
    assert min(e for m, _, _, e in active if m > 1) == 11
    assert min(e for m, _, _, e in active if m == 64) == 21
    assert sum(n for (m, _, p), n in peaks.items() if m == 64 and p > 1) == 9973
    assert sum(n for (m, _, p), n in peaks.items() if m == 64 and p > 2) == 166
    assert sum(live.values()) == 463640
    assert sum(n for (m, _), n in live.items() if m == 64) == 44520
    assert sum(n for (m, b), n in live.items() if m == 64 and 141 <= b <= 184) == 40053
    print(len(seen), "unique individual layer calls")
    return fixtures, used


def pair(c, base, variant, rounds):
    samples = c["samples_us"]
    for k in (base, variant):
        assert len(samples[k]) == rounds and all(
            math.isfinite(v) and v > 0 for v in samples[k]
        )
        assert c["median_us"][k] == median(samples[k])
    a, b = c["median_us"][base], c["median_us"][variant]
    wins = sum(y < x for x, y in zip(samples[base], samples[variant], strict=True))
    result = {
        "baseline": base,
        "candidate": variant,
        "wins": wins,
        "speedup": round(a / b, 4),
        "passed": b < a and wins * 2 > rounds,
    }
    return result


def timing(run, report, fixtures, *, ablation=False):
    sources(report)
    assert (
        report["arch"].split(":")[0] == "gfx1151" and not report["driver_arch_override"]
    )
    options = report["options"]
    cases = report["cases"]
    rows = fixtures[options["cohort"]]
    if options["cases"] == ["all"]:
        assert cases.keys() == rows.keys()
    metrics = {}
    for label, c in cases.items():
        expected = rows[label]
        assert all(c[k] == v for k, v in expected.items()), (run, label)
        if options["profile"]:
            continue
        assert c["repeats"] == options["repeats"]
        assert c["order"] == list(c["samples_us"]) == report["order"]
        assert all(c["bitwise_equal_to_first"].values())
        assert max(c["max_abs_error"].values()) <= 0.008
        pairs = [pair(c, "07", k, options["rounds"]) for k in report["order"][1:]]
        assert pairs == c["comparison"]
        if "triton" in c["order"]:
            assert c["vllm_entrypoint"] == "TritonExperts.apply"
            assert c["vllm_tuned_or_override"] is False
            pairs.append(pair(c, "triton", "solution", options["rounds"]))
            assert pairs[-1] == c["vs_triton"]
        for p in pairs:
            if not ablation and p["candidate"] != "solution":
                continue
            base, candidate = p["baseline"], p["candidate"]
            a, b = c["median_us"][base], c["median_us"][candidate]
            metrics.setdefault((base, candidate), []).append(
                (a / b, p["wins"], p["passed"])
            )
            if candidate == "solution":
                assert p["passed"], (run, label, p)
            workers = (
                math.ceil(c["batches"] / 2) + 6
                if 141 <= c["batches"] <= 184
                else c["batches"]
            )
            yield {
                "run": run,
                "flydsl": report["flydsl"],
                "case": label,
                "step": c["step"],
                "layer": c["layer"],
                "m": c["m"],
                "active": c["active"],
                "peak": c["peak"],
                "batches": c["batches"],
                "counted_workers": workers if candidate == "solution" else "",
                "baseline": base,
                "candidate": candidate,
                "baseline_us": a,
                "candidate_us": b,
                "speedup": p["speedup"],
                "wins": p["wins"],
                "rounds": options["rounds"],
                "replays": c["repeats"],
                "passed": p["passed"],
            }
    for key, values in metrics.items():
        ratios, wins, passed = zip(*values, strict=True)
        print(
            f"{run} {' / '.join(key)}   {sum(passed)}/{len(passed)}   {geometric_mean(ratios):.5f}×   {sum(wins)}/{len(wins) * options['rounds']} rounds"
        )


def steps(used):
    file = HERE / "steps.npz"
    with np.load(file) as routes:
        for run, report in load("steps").items():
            sources(report)
            assert report["routes"] == digest(file.read_bytes())
            assert len(report["cases"]) == 9
            taken = set()
            for label, c in report["cases"].items():
                assert c["step"] not in used | taken
                taken.add(c["step"])
                assert int(routes[label + "_step"]) == c["step"]
                assert (
                    routes[label + "_ids"].shape
                    == routes[label + "_weights"].shape
                    == (40, c["m"], 8)
                )
                assert c["layers"] == 40 and set(c["exact_layers"].values()) == {40}
                assert c["repeats"] == 1
                assert max(c["max_abs_error"].values()) <= 0.008
                ps = [
                    pair(c, k, "solution", report["rounds"])
                    for k in report["sources"]
                    if k != "solution"
                ]
                assert c["comparisons"] == ps
                assert all(p["passed"] for p in ps), (label, ps)
            print(run, "nine complete routing steps in separate graphs")


def changing(report, fixtures):
    """Rebuild one graph-only total per pass over the changing inputs."""
    sources(report)
    assert report["routes"] == digest((HERE / "fixtures.zip").read_bytes())
    assert (
        report["arch"].split(":")[0] == "gfx1151" and not report["driver_arch_override"]
    )
    assert report["vllm_entrypoint"] == "TritonExperts.apply"
    assert not report["vllm_tuned_or_override"]
    labels = [
        f"{group}/{label}"
        for group, calls in fixtures.items()
        for label, call in calls.items()
        if call["m"] == 64
    ]
    random.Random(report["seed"]).shuffle(labels)
    assert labels == report["labels"] and len(labels) == 372
    names = ["07", "solution", "triton"]
    rounds = report["rounds"]
    assert report["orders"] == [list(order) for order in itertools.permutations(names)]
    assert rounds >= 12 and rounds % len(report["orders"]) == 0
    assert report["exact_replays"] == rounds * len(names) * len(labels)
    assert report["max_abs_error"].keys() == set(names)
    assert all(0 <= error <= 0.008 for error in report["max_abs_error"].values())
    for name in names:
        data = report["elapsed_ns"][name]
        assert len(data) == rounds
        for row in data:
            assert len(row) == len(labels) and all(
                type(t) is int and t > 0 for t in row
            )
        assert report["samples_us"][name] == [sum(row) / 1000 for row in data]
    pairs = [pair(report, base, "solution", rounds) for base in ("07", "triton")]
    assert report["comparisons"] == pairs and all(p["passed"] for p in pairs)
    print(report["exact_replays"], "changing-input graph replays verified", pairs)
    rows = []
    for i, label in enumerate(labels):
        group, key = label.split("/", 1)
        info = fixtures[group][key]
        samples = {
            name: [row[i] / 1000 for row in report["elapsed_ns"][name]]
            for name in names
        }
        medians = {name: median(values) for name, values in samples.items()}
        item = {"samples_us": samples, "median_us": medians}
        row = {
            "position": i,
            "case": label,
            "step": info["step"],
            "layer": info["layer"],
            "active": info["active"],
            "batches": info["batches"],
            "workers": participating_workers(info["batches"]),
            "rounds": rounds,
            "lesson07_us": round(medians["07"], 4),
            "lesson08_us": round(medians["solution"], 4),
            "triton_us": round(medians["triton"], 4),
        }
        for base in ("07", "triton"):
            result = pair(item, base, "solution", rounds)
            assert result["passed"], (label, result)
            row["speedup_vs_" + base] = result["speedup"]
            row["wins_vs_" + base] = result["wins"]
        rows.append(row)
    for base in ("07", "triton"):
        wins = sum(row["wins_vs_" + base] for row in rows)
        print(
            f"Changing inputs vs {base}, {len(rows)} cases passed, {wins}/{len(rows) * rounds} rounds"
        )
    return rows


def counters(report):
    with (RESULTS / "counters.csv").open() as f:
        rows = csv.DictReader(f)
        for label, item in report["cases"].items():
            for kernel in item["order"]:
                if kernel == "grid":
                    prefix = [
                        "_clear_impl",
                        "_count_impl",
                        "_index_impl",
                        "_scatter_impl",
                    ]
                else:
                    prefix = [] if kernel == "07" else ["_schedule_impl"]
                for call in range(1, report["options"]["profile"] + 1):
                    for i, name in enumerate([*prefix, "_moe_bf16", "_combine_impl"]):
                        row = next(rows)
                        assert (row["case"], row["backend"], int(row["call"])) == (
                            label,
                            kernel,
                            call,
                        )
                        assert (
                            int(row["stage"]) == i
                            and row["kernel"].rsplit("_", 1)[0] == name
                        )
                        assert all(
                            math.isfinite(float(v)) and float(v) >= 0
                            for k, v in row.items()
                            if k.startswith(("SQ_", "FETCH_"))
                        )
        assert next(rows, None) is None


def screens():
    # Read the captured draft sources as data. Do not extract or run any code.
    hashes, required = set(), set()
    with tarfile.open(RESULTS / "screens.tar.xz", "r|xz") as archive:
        for entry in archive:
            if entry.name.startswith("sources/"):
                hashes.add(digest(archive.extractfile(entry).read()))
            elif entry.name.endswith(".json"):
                j = json.load(archive.extractfile(entry))
                required.update(
                    v["sha256"]
                    for k, v in j.get("sources", {}).items()
                    if k != "triton"
                )
                required.update(j.get("source_sha256", {}).values())
    assert required == hashes
    print(len(hashes), "screening source hashes matched")


def table(rows, target, write):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if write:
        target.write_text(buf.getvalue())
    assert target.read_text() == buf.getvalue()
    print(len(rows), "rows verified in", target.name)


def main(write):
    fixtures, used = check_routes()
    rows = []
    reports = load("routes")
    assert {r["options"]["cohort"] for r in reports.values()} == fixtures.keys()
    for run, r in reports.items():
        rows.extend(timing(run, r, fixtures))
    for version, base, count in (
        ("0.4.1", "07", 382),
        ("0.5.5", "07", 180),
        ("0.5.5", "triton", 180),
    ):
        group = [r for r in rows if r["flydsl"] == version and r["baseline"] == base]
        assert len(group) == count and all(r["passed"] for r in group)
        ratios = [r["baseline_us"] / r["candidate_us"] for r in group]
        wins = sum(r["wins"] for r in group)
        rounds = sum(r["rounds"] for r in group)
        print(
            f"FlyDSL {version} vs {base}, {count} calls, {wins}/{rounds} rounds, "
            f"mean {geometric_mean(ratios):.5f}×, minimum {min(ratios):.5f}×"
        )
    for run, r in load("controls").items():
        rows.extend(timing(run, r, fixtures, ablation=True))
        if r["options"]["profile"]:
            counters(r)
    for run, r in load("replay-checks").items():
        sources(r)
        tests = [t for series in r["series"] for t in series["tests"]]
        assert r["replayed_inputs"] == len(tests) == 145
        assert all(0 <= t["max_tolerance_fraction"] <= 1 for t in tests)
    steps(used)
    check_workers(load("workers"), COUNTED.read_text())
    screens()
    table(rows, RESULTS / "comparisons.csv", write)
    table(changing(load("changing"), fixtures), RESULTS / "changing.csv", write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--write", action="store_true", help="Regenerate both comparison CSVs"
    )
    main(p.parse_args().write)
