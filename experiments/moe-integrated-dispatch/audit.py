"""Check the archived selector decisions, examples, graph samples and profiler pairs."""

import csv
import hashlib
import json
import math
import statistics
import subprocess
import zipfile
from collections import Counter
from functools import cache

import integration as env
import numpy as np
from check_dispatch import EDGES, FORCED
from integration import changing, compare
from profile_dispatch import CASES, STAGES
from recheck import flagged
from replay_dispatch import copies_for, fixtures
from switch_route import CASE

RESULTS = env.HERE / "results"


# The archived timings refer to the original capstone and validation driver.
# Verify those three files against the Git objects that produced the recordings.
@cache
def archived_digest(path):
    relative = path.relative_to(env.ROOT)
    blob = subprocess.check_output(
        ["git", "show", f"6ec8a11164ca890eb45db9818c4592b15a20ffb8:{relative}"],
        cwd=env.ROOT,
    )
    return hashlib.sha256(blob).hexdigest()


def read(file, driver):
    data = json.loads((RESULTS / f"{file}.json").read_text())
    path = env.HERE / f"{driver}.py"
    sources = env.sources()
    if file not in ("validation", "switch"):
        solution = env.CAPSTONES["nvfp4"]
        for lesson in (solution, solution.with_name("practice.py")):
            sources[str(lesson.relative_to(env.ROOT))] = archived_digest(lesson)
    digest = archived_digest if file == "native-validation" else compare.digest
    assert data["driver"] == digest(path)
    assert data["sources"] == sources
    assert data["software"]["arch"] == "gfx1151"
    return data


def finite(errors):
    assert all(math.isfinite(x) and x >= 0 for x in errors)


def validation():
    data = read("validation", "check_dispatch")
    native = read("native-validation", "check_dispatch")
    assert data["software"]["flydsl"] == "0.4.1"
    assert native["software"]["flydsl"] == "0.5.5"
    assert all(data[k] == native[k] for k in ("edges", *env.KINDS))
    assert len(data["nvfp4_layouts"]) == 5
    finite([data["nvfp4_expert_offset"], *data["nvfp4_layouts"].values()])
    assert list(data["edges"]) == list(map(str, EDGES))
    for kind in env.KINDS:
        auto = env.load(env.CAPSTONES[kind])
        files = data[kind]["files"]
        assert "Practice not finished:" in files["starter"]
        assert "Exercise passed:" in files["completed"] == files["solution"]
        checks = data[kind]["forced"]
        assert set(checks) == {
            f"{s}/{c.name}" for s in FORCED[kind] for c in auto.Config
        }
        for states in checks.values():
            assert set(states) == {"original", "empty", "skew", "split", "restored"}
            assert states["empty"] == 0
            finite(states.values())
        for t, record in data["edges"].items():
            selected, _ = env.pair(kind, (int(t), *env.QWEN))
            assert record[kind]["preset"] == selected.name
            finite([record[kind]["error"]])
        for t in range(8193):
            for dims in [env.QWEN, (64, 16, 64, 4)]:
                shape = (t, *dims)
                assert auto.select_config(*shape).value == env.original(kind, shape)


def check_case(case, name, tokens, rounds):
    path = compare.REPLAYS / (name + ".npz")
    assert case["sha256"] == compare.digest(path)
    with np.load(path) as trace:
        ids = trace["topk_ids"]
        assert ids.shape == (tokens, compare.TOP) and tokens == case["tokens"]
        counts = np.bincount(ids.ravel(), minlength=compare.E)
    assert case["active"] == np.count_nonzero(counts) and case["peak"] == counts.max()
    for kind in env.KINDS:
        record = case[kind]
        shape = (tokens, *env.QWEN)
        preset, modules = env.pair(kind, shape)
        assert record["preset"] == preset.name
        spec = env.specs(modules["integrated"], shape)
        assert record["workspace_bytes"] == sum(
            math.prod(size) * dtype.itemsize for size, dtype in spec.values()
        )
        assert record["copies"] == copies_for(kind, case["active"])
        assert record["repeats"] == (
            12 if tokens <= 4 else 4 if tokens <= 128 else 2 if tokens <= 1000 else 1
        )
        assert len(record["max_abs_error"]) == 2
        finite(record["max_abs_error"])
        assert set(record["samples_us"]) == set(record["median_us"]) == set(modules)
        for label, series in record["samples_us"].items():
            assert len(series) == rounds and all(
                math.isfinite(t) and t > 0 for t in series
            )
            assert statistics.median(series) == record["median_us"][label]


def timing():
    first = read("paired", "replay_dispatch")
    more = read("recheck", "recheck")
    assert first["rounds"] == 12 and more["rounds"] == 48
    assert more["paired"] == compare.digest(RESULTS / "paired.json")
    assert set(more["cases"]) == set(flagged(first))
    assert len(first["cases"]) == 125 and list(first["cases"]) == [
        k for k, _, _ in fixtures()
    ]
    for key, name, tokens in fixtures():
        for data in (first, more):
            if key in data["cases"]:
                check_case(data["cases"][key], name, tokens, data["rounds"])
    rotating = first["changing"]
    assert rotating["archive"] == compare.digest(changing.ARCHIVE)
    with zipfile.ZipFile(changing.ARCHIVE) as archive:
        names = {
            member.split("/")[0] + "/" + row["case"]
            for member in archive.namelist()
            if member.endswith("/manifest.csv")
            for row in csv.DictReader(archive.read(member).decode().splitlines())
            if int(row["m"]) == 64
        }
    assert len(names) == 372 and set(rotating["max_abs_error"]) == names
    for errors in rotating["max_abs_error"].values():
        assert set(errors) == set(env.KINDS)
        finite(errors.values())
    for kind in env.KINDS:
        medians = [c[kind]["median_us"] for c in first["cases"].values()]
        ratios = [m["integrated"] / m["original"] for m in medians]
        presets = Counter(c[kind]["preset"] for c in first["cases"].values())
        assert set(presets) == {p.name for p in env.load(env.CAPSTONES[kind]).Config}
        print(kind, dict(presets))
        print(
            "Median time ratio",
            round(statistics.median(ratios), 6),
            "range",
            min(ratios),
            max(ratios),
        )
    return first


def switch(first):
    data = read("switch", "switch_route")
    assert data["fixture"] == first["cases"]["queue1/" + compare.CASES[CASE]]["sha256"]
    for kind in env.KINDS:
        before, after, restored = data[kind]
        assert before == restored and not before["contains_route"]
        assert after["contains_route"] and 4 in after["changed_tokens"]
        assert not before["changed_tokens"]
        if kind == "bf16":
            assert before["work"] == {"fused": 168, "grouped": 43}
            assert after["work"] == {"fused": 167, "grouped": 44}
            assert before["descriptor"] == [98, 924, 16, 84, 1]
            assert after["descriptor"] == [98, 924, 17, 84, 1]
        else:
            assert before["totals"] == [195, 2528, 95] and after["totals"] == [
                196,
                2528,
                94,
            ]
            assert before["descriptor"] == [28, 154, 4] and after["descriptor"] == [
                28,
                154,
                5,
            ]
            assert (
                before["gate_control"] == "BATCHED"
                and after["gate_control"] == "MEDIUM"
            )
            assert set(after["changed_tokens"]) - {4} <= {
                d[0] // 8 for d in after["gate_deltas"]
            }


def profile():
    data = read("profile", "profile_dispatch")
    with (RESULTS / "counters.csv").open() as f:
        packets = list(csv.DictReader(f))
    expected = []
    for name in CASES:
        path = compare.REPLAYS / (compare.CASES.get(name, name) + ".npz")
        with np.load(path) as trace:
            t = len(trace["topk_ids"])
        for kind in env.KINDS:
            preset, modules = env.pair(kind, (t, *env.QWEN))
            expected.extend([name, t, kind, preset.name, v] for v in modules)
    assert expected == data["calls"]
    stages = [
        (case, str(t), k, p, v, stage)
        for case, t, k, p, v in expected
        for stage in STAGES[k][p]
    ]
    assert stages == [
        (r["case"], r["tokens"], r["kind"], r["preset"], r["variant"], r["stage"])
        for r in packets
    ]
    for field in ("grid", "threads", "lds", "scratch", "SQ_WAVES_sum"):
        assert [p[field] for p in packets if p["variant"] == "original"] == [
            p[field] for p in packets if p["variant"] == "integrated"
        ]
    assert all(r["scratch"] == "0" for r in packets)
    print(len(packets) // 2, "paired dispatches")


def native():
    data = read("native", "native")
    assert data["software"]["vllm_commit"] == "591087e9addd6ab73c4d4f2caf384af4c21b3f33"
    assert data["software"]["flydsl"] == "0.5.5"
    assert list(data["cases"]) == list(CASES)
    assert data["rounds"] == 12
    for kind in env.KINDS:
        ratios, presets = [], set()
        for name, case in data["cases"].items():
            path = compare.REPLAYS / (compare.CASES.get(name, name) + ".npz")
            assert case["sha256"] == compare.digest(path)
            with np.load(path) as trace:
                ids = trace["topk_ids"]
                assert case["tokens"] == len(ids)
                assert case["active"] == len(np.unique(ids))
            preset, _ = env.pair(kind, (case["tokens"], *env.QWEN))
            record = case[kind]
            assert record["preset"] == preset.name
            presets.add(preset)
            assert record["copies"] == copies_for(kind, case["active"])
            for label in ("triton", "integrated"):
                samples = record["samples_us"][label]
                assert len(samples) == 12 and all(
                    math.isfinite(t) and t > 0 for t in samples
                )
                assert statistics.median(samples) == record["median_us"][label]
                assert len(record["max_abs_error"][label]) == 2
                finite(record["max_abs_error"][label])
            assert (
                compare.compare(record, "triton", "integrated") == record["comparison"]
            )
            ratios.append(record["comparison"]["speedup"])
        assert presets == set(env.load(env.CAPSTONES[kind]).Config)
        print(kind, "native median speedup", statistics.median(ratios))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    validation()
    switch(timing())
    profile()
    native()
    print("Recorded checks and sources agree.")
