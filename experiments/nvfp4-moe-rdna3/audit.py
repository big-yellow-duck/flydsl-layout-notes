"""Recompute the tables and check the recorded promotion and replay evidence."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import random
import statistics
import tarfile
import tempfile
import zipfile
from pathlib import Path

import compare
import counters
import numpy as np
import replay

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
UPDATED = ("01", "02", "03")
RUNS = (
    ("lessonsA", "01", "02"),
    ("lessonsA", "02", "03"),
    ("lessonsA", "03", "04"),
    ("d5final", "04", "decode/05"),
    ("d6small", "decode/05", "decode/small/06"),
    ("d7tiny", "decode/small/06", "decode/small/07"),
    ("s8", "decode/small/07", "decode/small/08"),
    ("d6bat", "decode/05", "decode/batched/06"),
    ("d7batch", "decode/batched/06", "decode/batched/07"),
    ("m8", "decode/batched/07", "decode/batched/08"),
    ("m9", "decode/batched/08", "decode/batched/09"),
    ("pref5", "04", "prefil/05"),
    ("medfinal", "prefil/05", "prefil/medium/06"),
    ("p6", "prefil/05", "prefil/06"),
    ("p7final", "prefil/06", "prefil/07"),
    ("p8", "prefil/07", "prefil/08"),
    ("p9", "prefil/08", "prefil/09"),
    ("p10final", "prefil/09", "prefil/10"),
)


def baseline_digests():
    with tarfile.open(RESULTS / "palette-trials.tar.xz", "r:xz") as tar:
        original = json.load(tar.extractfile("original/lessonsA.json"))
        digests = {}
        for label in UPDATED:
            source = tar.extractfile(f"baseline/old{label}.py").read()
            digests[label] = hashlib.sha256(source).hexdigest()
            assert digests[label] == original["sources"][label]
        for path in tar.getnames():
            if path.startswith("trials/"):
                trial = json.load(tar.extractfile(path))
                for digest in trial["sources"].values():
                    source = tar.extractfile(f"sources/{digest}.py").read()
                    assert hashlib.sha256(source).hexdigest() == digest, path
        return digests


def report(name, compressed=False):
    if compressed:
        data = json.loads(gzip.decompress((RESULTS / f"{name}.json.gz").read_bytes()))
    else:
        data = json.loads((RESULTS / f"{name}.json").read_bytes())
    assert data["software"]["harness"] == compare.digest(HERE / "compare.py"), name
    assert data["software"]["arch"] == "gfx1151"
    if compressed:
        driver = {
            "tiles": "tiles",
            "changing": "changing",
            "choices": "choices",
            "progression": "choices",
        }.get(name, "replay")
        assert data["software"]["driver"] == compare.digest(HERE / f"{driver}.py")
        assert data["software"]["replay"] == compare.digest(HERE / "replay.py")
        assert data["policy"] == [list(rule) for rule in replay.POLICY]
        expected = {lesson for _, lesson in replay.POLICY}
        if name == "progression":
            expected.update(("01", "04"))
        assert set(data["sources"]) == expected
    else:
        assert set(data["sources"]) == set(data["args"]["variants"])
    if name == "lessonsA":
        assert data["args"]["cases"] == list(compare.CASES)
        assert data["args"]["variants"] == [
            *("old" + k for k in UPDATED),
            *UPDATED,
            "04",
        ]
        for label, digest in baseline_digests().items():
            assert data["sources"]["old" + label] == digest
    for label, digest in data["sources"].items():
        if name == "lessonsA" and label.startswith("old"):
            continue
        # The extended run used the trial name before installation as 03.
        if name == "long-windows" and label == "hw82":
            label = "03"
        assert compare.digest(compare.module_path(label)) == digest, (name, label)
    return data


def timing(case, rounds):
    assert set(case["samples_us"]) == set(case["median_us"])
    for key, samples in case["samples_us"].items():
        assert len(samples) == rounds and all(
            x > 0 and math.isfinite(x) for x in samples
        )
        assert statistics.median(samples) == case["median_us"][key], key
        if "max_error" in case:
            errors = case["max_error"][key]
            if isinstance(errors, list):
                assert len(errors) == 2
            else:
                errors = [errors]
            assert all(math.isfinite(error) and error >= 0 for error in errors)
    for pair in case["comparisons"]:
        assert compare.compare(case, pair["baseline"], pair["candidate"]) == pair


def check_routes(path, case, tokens):
    with np.load(path) as fixture:
        ids, weights = fixture["topk_ids"], fixture["topk_weights"]
        assert ids.shape == weights.shape == (tokens, compare.TOP)
        assert np.isfinite(weights).all()
        assert ids.min() >= 0 and ids.max() < compare.E
        counts = np.bincount(ids.flatten())
        assert case["active"] == np.count_nonzero(counts)
        if "peak" in case:
            assert case["peak"] == counts.max()
        return counts[counts > 0]


def fixture(name, case):
    path = compare.REPLAYS / (compare.CASES.get(name, name) + ".npz")
    assert compare.digest(path) == case["sha256"], name
    counts = check_routes(path, case, case["tokens"])
    size = case["active"] * 3 * compare.I * compare.H * 9 // 16
    assert case["copies"] == math.ceil(64 * 2**20 / size)
    assert case.get("weight_bytes", size) == size
    return counts


def check_changing(data):
    archive = (
        compare.ROOT
        / "experiments/bf16-expert-ownership/08-counted-decode/fixtures.zip"
    )
    assert compare.digest(archive) == data["archive"]
    cases = data["cases"]
    labels = []
    counts = {}
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if not name.endswith("/manifest.csv"):
                continue
            for row in csv.DictReader(io.TextIOWrapper(z.open(name))):
                if int(row["m"]) == 64:
                    label = name.split("/")[0] + "/" + row["case"]
                    labels.append(label)
                    counts[label] = check_routes(
                        io.BytesIO(z.read(label + ".npz")), cases[label], 64
                    )
    random.Random(data["args"]["seed"]).shuffle(labels)
    assert list(cases) == labels and len(labels) == 372
    timing(data["total"], data["args"]["rounds"])
    for key, totals in data["total"]["samples_us"].items():
        for i, total in enumerate(totals):
            parts = [round(c["samples_us"][key][i] * 1000) for c in cases.values()]
            assert sum(parts) == round(total * 1000)
    return counts


def row_work(counts, lesson):
    """Model row padding and repeat visits to a weight panel from the actual IDs."""

    def tiles(rows):
        return int(((counts + rows - 1) // rows).sum())

    routes = int(counts.sum())
    if lesson in ("decode/small/07", "decode/small/08"):
        gate_tiles = down_tiles = gate_rows = down_rows = routes
    elif lesson == "decode/batched/07":
        gate_tiles, down_tiles = tiles(4), tiles(16)
        gate_rows, down_rows = 4 * gate_tiles, 16 * down_tiles
    elif lesson == "decode/batched/09":
        # Only one 16-row tile is needed for each short expert. Gate/up
        # replaces those tiles with one 4-row dot tile per short expert.
        gate_tiles = down_tiles = tiles(16)
        down_rows = 16 * down_tiles
        gate_rows = down_rows - 12 * int(np.count_nonzero(counts <= 4))
    elif lesson == "prefil/medium/06":
        gate_tiles = down_tiles = tiles(32)
        gate_rows = down_rows = 32 * gate_tiles
    elif lesson == "prefil/10":
        # A 96-row gate tile skips an empty 48-row wave group. The
        # final 1–32 down rows go to the half-sized cooperative kernel.
        gate_tiles, down_tiles = tiles(96), tiles(64)
        gate_rows, down_rows = 48 * tiles(48), 32 * tiles(32)
    else:
        raise ValueError(f"Missing row model for {lesson}")
    assert min(gate_rows, down_rows) >= routes
    return {
        "gate_tiles": gate_tiles,
        "down_tiles": down_tiles,
        "gate_row_slots": gate_rows,
        "down_row_slots": down_rows,
        "useful_row_fraction": round(3 * routes / (2 * gate_rows + down_rows), 6),
        "panel_visits_per_expert": round(
            (2 * gate_tiles + down_tiles) / (3 * len(counts)), 6
        ),
    }


def palette_table():
    for row in promotions(("lessonsA", "old" + k, k) for k in UPDATED):
        yield {**row, "saved_pct": round(100 * (1 - row["new_us"] / row["old_us"]), 3)}


def promotions(runs=RUNS):
    for run, old, new in runs:
        data = report(run)
        args = data["args"]
        assert not (args["quick"] or args["hot"] or args["profile"])
        assert args["rounds"] >= 2 and args["rounds"] % 2 == 0
        assert list(data["cases"]) == args["cases"]
        for name, trial in data["cases"].items():
            fixture(name, trial)
            timing(trial, args["rounds"])
            assert all(len(trial["max_error"][key]) == 2 for key in (old, new))
            quality = compare.compare(trial, old, new)
            assert quality["passed"], (run, name, old, new)
            yield {
                "run": run,
                "baseline": old,
                "lesson": new,
                "case": name,
                "tokens": trial["tokens"],
                "active": trial["active"],
                "peak": trial["peak"],
                "old_us": round(trial["median_us"][old], 4),
                "new_us": round(trial["median_us"][new], 4),
                "speedup": round(quality["speedup"], 6),
                "wins": quality["wins"],
                "rounds": args["rounds"],
            }


def replay_table():
    for suite in ("queue1", "small", "int4", "changing", "tiles"):
        data = report(suite, True)
        changing = suite == "changing"
        tuning = suite == "tiles"
        assert data["args"]["rounds"] == 12
        if changing:
            recorded_counts = check_changing(data)
        elif tuning:
            assert list(data["cases"]) == data["args"]["cases"]
        else:
            manifest = dict(replay.suite(suite))
            assert list(data["cases"]) == list(manifest)
            assert not any(data["args"][k] for k in ("quick", "hot", "profile"))
            for name, trial in data["cases"].items():
                assert trial["domain"] == manifest[name]["domain"]
                assert trial["tokens"] == int(manifest[name]["m"])
        for name, c in data["cases"].items():
            counts = recorded_counts[name] if changing else fixture(name, c)
            n = 64 if changing else c["tokens"]
            lesson = data["lesson"] if changing else c["lesson"]
            assert replay.choose(n) == lesson
            rounds = data["args"]["rounds"]
            timing(c, rounds)
            us = c["median_us"]
            assert set(c["max_error"]) == set(us)
            if tuning:
                assert set(c["configs"]) == (set(us) - {"selected"}) | set(
                    c["rejected"]
                )
                assert set(us).isdisjoint(c["rejected"])
            else:
                assert set(us) == {"bf16", "triton", "selected"}
            best = (
                min((k for k in us if k != "selected"), key=us.get)
                if tuning
                else "triton"
            )
            paired = compare.compare(c, best, "selected")
            assert paired == c["comparisons"][-1]
            time = us["selected"]
            yield {
                "suite": suite,
                "case": name,
                "lesson": lesson,
                "tokens": n,
                "active": len(counts),
                "peak": int(counts.max()),
                "copies": c.get("copies", 1),
                "flydsl_us": round(time, 4),
                "bf16_us": round(us["bf16"], 4) if "bf16" in us else "",
                "triton_us": round(us["triton"], 4),
                "comparison": best,
                "comparison_us": round(us[best], 4),
                "speedup": round(paired["speedup"], 6),
                "wins": paired["wins"],
                "rounds": rounds,
                "weight_GBs": round(
                    c["active"] * 3 * compare.H * compare.I * 9 / 16 / time / 1e3, 3
                ),
                "useful_TFLOPs": round(
                    6 * compare.TOP * n * compare.H * compare.I / time / 1e6, 3
                ),
                **row_work(counts, lesson),
            }


def choice_table():
    """Use the same recorded calls to measure the cost of the shape-only choice."""
    data = report("choices", True)
    assert data["software"]["changing"] == compare.digest(HERE / "changing.py")
    assert data["lesson"] == replay.choose(64) == "decode/batched/07"
    mixed, medium, selected = data["args"]["variants"]
    assert (mixed, medium, selected) == (
        "decode/batched/09",
        "prefil/medium/06",
        "selected",
    )
    rounds = data["args"]["rounds"]
    assert rounds == 12
    counts = check_changing(data)
    for name, case in data["cases"].items():
        timing(case, rounds)
        us = case["median_us"]
        assert set(case["max_error"]) == set(us) == {selected, mixed, medium}
        winner = min(us, key=us.get)
        dots = row_work(counts[name], data["lesson"])
        yield {
            "case": name,
            "active": case["active"],
            "peak": case["peak"],
            "four_row_tiles": dots["gate_tiles"],
            "sixteen_row_tiles": dots["down_tiles"],
            "selected_us": round(us[selected], 4),
            "mixed_us": round(us[mixed], 4),
            "medium_us": round(us[medium], 4),
            "mixed_wins": compare.compare(case, selected, mixed)["wins"],
            "medium_wins": compare.compare(case, selected, medium)["wins"],
            "rounds": rounds,
            "fastest": data["lesson"] if winner == selected else winner,
            "selected_over_fastest": round(us[selected] / us[winner], 6),
        }


def progression_table():
    data = report("progression", True)
    args = data["args"]
    assert args["suite"] == "progression"
    assert args["variants"] == ["01", "04", "selected"]
    assert not (args["quick"] or args["hot"] or args["profile"])
    assert list(data["cases"]) == args["cases"] == list(report("lessonsA")["cases"])
    for name, case in data["cases"].items():
        fixture(name, case)
        timing(case, args["rounds"])
        assert case["lesson"] == replay.choose(case["tokens"])
        assert set(case["max_error"]) == set(args["variants"])
        first, common = case["comparisons"]
        assert first == compare.compare(case, "01", "selected")
        assert common == compare.compare(case, "04", "selected")
        yield {
            "case": name,
            "tokens": case["tokens"],
            "lesson": case["lesson"],
            "initial_us": round(case["median_us"]["01"], 4),
            "common_us": round(case["median_us"]["04"], 4),
            "selected_us": round(case["median_us"]["selected"], 4),
            "over_initial": round(first["speedup"], 6),
            "over_common": round(common["speedup"], 6),
            "wins_vs_initial": first["wins"],
            "wins_vs_common": common["wins"],
            "rounds": args["rounds"],
        }


def verify_files():
    # The final integration bundles the six measured schedules. It is
    # covered by standalone and GPU checks, outside the promotion ladder.
    labels = {"01", "11"} | {candidate for _, _, candidate in RUNS}
    record = json.loads((RESULTS / "validation.json").read_text())
    assert record["software"] == report("lessonsA")["software"]
    validation = record["checks"]
    assert set(validation) == labels
    assert {compare.module_path(k) for k in labels} == set(
        compare.LESSONS.rglob("solution.py")
    )
    for name, check in validation.items():
        assert check["sha256"] == compare.digest(compare.module_path(name))
        assert (
            check["completed"] == check["solution"]
            and "Exercise passed" in check["completed"]
        )
        assert "Practice not finished" in check["starter"]
        tests = [v for k, v in check.items() if k.startswith("(")]
        assert len(tests) >= 6 and all(
            set(t) == {"original", "mixed", "empty", "skew", "restored"} for t in tests
        )
        for errors in tests:
            assert errors["empty"] == 0
            assert all(math.isfinite(v) and v >= 0 for v in errors.values())
    with tarfile.open(RESULTS / "experiments.tar.xz", "r:xz") as tar:
        entries = csv.DictReader(io.TextIOWrapper(tar.extractfile("files.csv")))
        digests = {row["path"]: row["sha256"] for row in entries}
        assert set(tar.getnames()) == set(digests) | {"files.csv"}
        for name, digest in digests.items():
            content = tar.extractfile(name).read()
            assert hashlib.sha256(content).hexdigest() == digest, name
        history = csv.DictReader(io.TextIOWrapper(tar.extractfile("history.csv")))
        for row in history:
            run = json.load(tar.extractfile(f"reports/{row['run']}.json"))
            assert (
                digests[row["file"]] == row["sha256"] == run["sources"][row["variant"]]
            )
        verify_profiles(tar)


def verify_profiles(tar):
    """Rebuild the stage labels from the original rocprofv3 packets."""
    with (RESULTS / "counters.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    rebuilt = []
    observed = set()
    original = baseline_digests()
    with tempfile.TemporaryDirectory() as directory:
        packets = Path(directory) / "dispatch.csv"
        for run in dict.fromkeys(row["run"] for row in rows):
            data = json.load(tar.extractfile(f"reports/{run}.json"))
            assert data["args"]["profile"] > 0
            for label, digest in data["sources"].items():
                # These packets predate the palette and load-width changes.
                if label in original:
                    assert original[label] == digest
                else:
                    assert compare.digest(compare.module_path(label)) == digest
                observed.add(label)
            packets.write_bytes(tar.extractfile(f"counters/{run}.csv").read())
            for dispatch in counters.summarize(data, packets):
                result = {"run": run, **dispatch}
                rebuilt.append({k: str(result.get(k, "")) for k in rows[0]})
    assert observed == {"01"} | {candidate for _, _, candidate in RUNS}
    assert rebuilt == rows


def verify_controls():
    data = json.loads((RESULTS / "controls.json").read_text())
    assert data["read"]["MiB"] == 256
    for key, unit in (("read", "GBs"), ("matmul", "TFLOPs")):
        trial = data[key]
        timing({**trial, "comparisons": []}, data["args"]["rounds"])
        rates = {}
        for label, us in trial["median_us"].items():
            if key == "read":
                rates[label] = trial["MiB"] * 2**20 / 1e3 / us
            else:
                rates[label] = 2 * int(label.rstrip("T")) ** 3 / 1e6 / us
        assert trial[unit] == rates and data[unit] == max(rates.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true", help="Regenerate the summary tables")
    args = p.parse_args()
    if not __debug__:
        p.error("Run Python with assertions enabled")
    for filename, source in (
        ("promotions", promotions),
        ("palette", palette_table),
        ("replays", replay_table),
        ("choices", choice_table),
        ("progression", progression_table),
    ):
        rows = list(source())
        path = RESULTS / (filename + ".csv")
        output = io.StringIO()
        writer = csv.DictWriter(output, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        if args.write:
            path.write_text(output.getvalue())
        assert path.read_text() == output.getvalue(), path
        print(filename, len(rows))
    extended = (("long-windows", "02", "hw82"), ("long-windows", "hw82", "04"))
    rows = list(promotions(extended))
    assert len(rows) == 6 and {r["case"] for r in rows} == {"m1224", "p8k", "p8h"}
    assert all(r["rounds"] == 40 for r in rows)
    verify_files()
    verify_controls()
    print("Recorded checks and sources agree.")


if __name__ == "__main__":
    main()
