"""Verify graph-only four-way gate holdouts against native and dense controls.

Run with PYTHONPATH=.. from lab1151. This review only reads files. It emits
a candidate table under the experiment folder for subsequent package tests.
"""

import argparse
import csv
import hashlib
import io
import math
from itertools import permutations, product
from pathlib import Path

from shared_mlp.review import records, stats

from .grid import clean
from .search import BASE, load, save

LAB = BASE.parents[2]
SHAPES = LAB.parent
PHASES = ("read", "warm", "rotate")
MODES = ("hip", "compiled")
ZERO = [0] * 3


def sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def source(plan, controls):
    h = hashlib.sha256()
    files = [Path(__file__).with_name("trial.py"), controls]
    files.extend(
        SHAPES / "shared_mlp" / (stem + ".py")
        for stem in ("gate4", "ordered", "wide", "bench")
    )
    files.extend((SHAPES / "hc_gated/bench.py", LAB / "graph_events.py", plan))
    for path in files:
        h.update(path.read_bytes())
    return h.hexdigest()


def verify_isa(base, plan):
    isa = records(base / "joint.isa.jsonl")
    for key, choices in plan.items():
        (spec,) = choices
        for stage, count in (("up", 2), ("down", 1)):
            (record,) = [
                r
                for r in isa
                if r["key"] == key and r["stage"] == stage and r["spec"] == spec[stage]
            ]
            assert record["valid"] and record["fresh"]
            assert len(record["stats"]) == count and all(map(clean, record["stats"]))


def control(rows, m, mid):
    return {
        "up": rows.get(f"gfx1151/{m}/{2 * mid}/2048/2112"),
        "down": rows.get(f"gfx1151/{m}/2048/{mid}/{mid}"),
    }


def key_name(k):
    m, tp = map(int, k.split("/"))
    assert m in (6, 7, 8, 16) and tp in (1, 2)
    return f"gfx1151/{m}/{1024 // tp}/2048/2112"


def verify(args, plan):
    base = args.base
    files = []
    signed = source(base / "hold.json", args.controls)
    table = load(args.controls)
    ctrlsha = sha(args.controls)
    final = load(args.latest) if args.latest else table
    targets = BASE.parent / "bf16"
    meta, *captures = records(targets / "capture.jsonl")
    assert meta["kv"] == "bfloat16" and meta["dtype"] == "torch.bfloat16"
    samples, seeds = {}, set()
    for act, layers, reverse in product(MODES, (1, 40), (False, True)):
        f = base / args.run / f"{act}_{layers}_{int(reverse)}.jsonl"
        files.append(f)
        rows = records(f)
        assert [r["key"] for r in rows] == sorted(plan, reverse=reverse)
        assert len({r["seed"] for r in rows}) == 1
        seeds.add(rows[0]["seed"])
        for r in rows:
            k = r["key"]
            m, tp = map(int, k.split("/"))
            assert (r["m"], r["tp"], r["rank"]) == (m, tp, tp - 1 if reverse else 0)
            assert (
                r["activation"] == act
                and r["layers"] == layers
                and r["reverse"] is reverse
            )
            assert (
                r["offset"] == 0
                and r["hold"]
                and r["weights"]
                and r["specs"] == plan[k]
                and len(plan[k]) == 1
            )
            assert r["source"] == signed and r["control_sha"] == ctrlsha
            assert (
                r["clock"] == "hip_event_per_replay"
                and Path(r["inputs"]).resolve() == targets / "shared"
            )
            (snap,) = [c for c in captures if c["m"] == m]
            assert snap["qsa_bf16"][str(m)] == 10
            assert (
                r["input_sha"]
                == snap["sha256"]["shared"]
                == sha(targets / "shared" / f"{m}.safetensors")
            )
            assert r["control"] == control(table, m, 512 // tp)
            assert r["control"] == control(final, m, 512 // tp), (
                "refresh affected dense control",
                k,
            )
            assert len(r["changes"]) == len(r["errors"]) == 4
            assert all(
                r["changes"][i] == ZERO and r["errors"][i] == 0 for i in (0, 1, 3)
            )
            assert all(0 <= e < 0.008 for e in r["errors"])
            assert r["rounds"] == 24 and sorted(map(tuple, r["orders"])) == list(
                permutations(range(4))
            )
            assert set(r["times"]) == ({"rotate"} if layers > 1 else {"read", "warm"})
            for vals in r["times"].values():
                assert len(vals) == 4 and all(
                    len(v) == 24 and all(t > 0 and math.isfinite(t) for t in v)
                    for v in vals
                )
            samples.setdefault((act, layers, k), []).append(r)
    assert len(seeds) == len(files) == 8
    for stem, n in (("search", 2), ("joint", 4)):
        for i in range(n):
            f = base / f"{stem}{i}.jsonl"
            assert not seeds.intersection(r["seed"] for r in records(f))
    return samples, files


def report(args):
    base = args.base
    plan = load(base / "hold.json")
    verify_isa(base, plan)
    samples, files = verify(args, plan)
    out = base / args.run / "verified"
    out.mkdir(exist_ok=True)
    rows = []
    routes = {}
    for key in sorted(plan, key=lambda k: tuple(map(int, k.split("/")))):
        name = key_name(key)
        subset = []
        for act, phase in product(MODES, PHASES):
            pair = samples[act, 40 if phase == "rotate" else 1, key]
            result = {
                k.removeprefix(phase + "_"): v for k, v in stats(pair, phase).items()
            }
            row = dict(key=name, activation=act, phase=phase, **result)
            subset.append(row)
        keep = all(r["passed"] for r in subset)
        if keep:
            routes[name] = plan[key][0]
        for r in subset:
            r["selected"] = keep
        rows.extend(subset)
        print(
            name,
            keep,
            "min saved %",
            round(min(r["min_gain_pct"] for r in subset), 2),
            "weak",
            [(r["activation"], r["phase"]) for r in subset if not r["passed"]],
        )
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    csv_file = out / "held.csv"
    if csv_file.exists():
        assert csv_file.read_text() == buf.getvalue()
    else:
        with csv_file.open("x") as f:
            f.write(buf.getvalue())
    path = out / "shared_gate4_routes.json"
    save(path, routes)
    files.extend(
        [base / "hold.json", base / "joint.isa.jsonl", args.controls, path, csv_file]
    )
    save(out / "proof.json", {str(f.resolve().relative_to(LAB)): sha(f) for f in files})
    print("accepted", len(routes), "/", len(plan))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--controls", type=Path, required=True)
    p.add_argument("--latest", type=Path)
    p.add_argument("--run", default="qualify")
    report(p.parse_args())
