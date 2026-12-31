"""Require bitwise parity and separate read, reuse and layer-rotation wins."""

import argparse
import csv
import hashlib
import io
import json
from itertools import permutations
from math import isfinite
from pathlib import Path

from hc_gated.review import comparison
from shared_mlp.review import stats

from real_roles import roles

from .grid import BASE, key, write

LAB = BASE.parents[2]


def load(p):
    return json.loads(p.read_bytes())


def digest(paths):
    h = hashlib.sha256()
    for path in paths:
        with path.open("rb") as f:
            for part in iter(lambda: f.read(1 << 20), b""):
                h.update(part)
    return h.hexdigest()


def signature(base, controls):
    here = Path(__file__).resolve().parent
    return digest(
        [
            here / "trial.py",
            here / "data.py",
            LAB.parent / "hc_gated/bench.py",
            LAB / "graph_events.py",
            base / "hold.json",
            controls,
        ]
    )


def input_sha(sid, m):
    root = BASE.parent / ("bf16_extra" if sid in (120, 154) else "bf16")
    folder = (
        "extra"
        if sid in (120, 154)
        else "hc"
        if sid in (111, 155)
        else "shared"
        if sid in (117, 112)
        else "stack_inputs"
    )
    meta, *rows = map(json.loads, (root / "capture.jsonl").read_text().splitlines())
    assert meta["kv"] == "bfloat16" and meta["dtype"] == "torch.bfloat16"
    (r,) = [r for r in rows if r["m"] == m]
    assert r["qsa_bf16"][str(m)] == 10
    result = r["sha256"][folder]
    assert digest([root / folder / f"{m}.safetensors"]) == result
    return result


def reviewed(args):
    plan = load(args.base / "hold.json")
    controls = load(args.controls)
    current = load(args.latest) if args.latest else controls
    sign = signature(args.base, args.controls)
    cases = {}
    with (args.base / "hold.csv").open() as f:
        for row in csv.DictReader(f):
            name = row["key"]
            assert name not in cases
            assert plan[name] == [json.loads(row["spec"])]
            assert int(row["wavefront_size"]) == 32
            assert not any(
                int(row[c])
                for c in (
                    "scratch",
                    "private_segment_fixed_size",
                    "vgpr_spill_count",
                    "sgpr_spill_count",
                )
            )
            cases[name] = row
    assert set(cases) == set(plan)
    seeds = set()
    by_case = {}
    rotation = {}
    for label in ("weight", "single"):
        for reverse in (0, 1):
            file = args.base / args.run / f"{label}{reverse}.jsonl"
            rows = list(map(json.loads, file.read_text().splitlines()))
            assert len(rows) == len(plan) and set(plan) == {r["key"] for r in rows}
            assert len({r["seed"] for r in rows}) == 1
            seeds.add(rows[0]["seed"])
            order = [(r["id"], r["m"]) for r in rows]
            assert order == sorted(order, reverse=bool(reverse))
            for r in rows:
                sid, m, name = r["id"], r["m"], r["key"]
                assert key(sid, m) == name
                assert (
                    r["reverse"] == bool(reverse)
                    and r["source"] == sign
                    and r["offset"] == 0
                )
                assert (
                    r["hold"]
                    and r["weights"] == "checkpoint"
                    and r["clock"] == "hip_event_per_replay"
                )
                assert r["rounds"] == 24 and sorted(map(tuple, r["orders"])) == list(
                    permutations(range(4))
                )
                assert r["specs"] == plan[name] and len(r["specs"]) == 1
                assert r["control"] == controls.get(name) == current.get(name), (
                    "control changed",
                    name,
                )
                count = 1 if label == "single" or sid in (120, 154) else roles[sid][3]
                assert r["layers"] == count and r["input_sha"] == input_sha(sid, m)
                assert set(r["times"]) == (
                    {"rotate"} if count > 1 else {"read", "warm"}
                )
                assert len(r["changes"]) == len(r["errors"]) == 4
                assert all(r["changes"][i] == 0 for i in (0, 1, 3))
                assert all(0 <= e < 0.007 for e in r["errors"])
                for ts in r["times"].values():
                    assert len(ts) == 4 and all(
                        len(v) == 24 and all(0 < x and isfinite(x) for x in v)
                        for v in ts
                    )
                if label == "weight":
                    rotation[name] = count
                by_case.setdefault((name, label), []).append(r)
    assert len(seeds) == 4
    for filename in ("screen", "checkpoint", "weight0"):
        path = args.base / f"{filename}.jsonl"
        if path.is_file():
            assert not seeds.intersection(
                r["seed"] for r in map(json.loads, path.read_text().splitlines())
            )
    return by_case, rotation


def qualify(args):
    batches, rotations = reviewed(args)
    out = args.base / args.run
    selected = {}
    exact = {}
    table = []
    for name in sorted(rotations):
        rows = []
        for label in ("weight", "single"):
            pair = batches[name, label]
            for phase in sorted(pair[0]["times"]):
                info = {
                    key.removeprefix(phase + "_"): v
                    for key, v in stats(pair, phase).items()
                }
                estimates = [(r, stats([r], phase)) for r in pair]
                passed = True
                for r, g in estimates:
                    threshold = max(1, 2 * g[f"{phase}_drift_pct"])
                    share = [comparison(r, phase, 3, i) for i in (0, 1)]
                    passed &= all(
                        100 * y >= threshold and wins >= 18 and order > 0
                        for y, wins, order in share
                    )
                rows.append(
                    {
                        "key": name,
                        "label": label,
                        "inputs": pair[0]["layers"],
                        "phase": phase,
                        **info,
                        "native_wins": passed,
                        "control_changes": max(e["changes"][2] for e in pair),
                        "max_sample_fp32": max(e["errors"][3] for e in pair),
                    }
                )
        for dest, field in ((selected, "passed"), (exact, "native_wins")):
            if all(r[field] for r in rows):
                dest[name] = batches[name, "weight"][0]["specs"][0]
        for r in rows:
            r["selected"] = name in selected
            r["beats_stock"] = name in exact
            table.append(r)
    csvfile = out / "held.csv"
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
    if csvfile.exists():
        assert csvfile.read_text() == stream.getvalue()
    else:
        with csvfile.open("x") as f:
            f.write(stream.getvalue())
    assert selected.keys() <= exact.keys()
    write(out / "fast.json", selected)
    write(out / "beat_stock.json", exact)
    print(
        "verified",
        len(rotations),
        "beat stock",
        len(exact),
        "also beat independent",
        len(selected),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--controls", type=Path, required=True)
    p.add_argument("--latest", type=Path)
    p.add_argument("--run", default="qualify")
    qualify(p.parse_args())
