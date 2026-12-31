"""Compare captured operators against independent and repeated controls."""

import argparse
import hashlib
import json
from statistics import mean, median

from rank import compare

from .targets import BASE, ROOT, controls, write

CANDIDATES = {"epilogue", "vector_store"}


def read(name):
    with (ROOT / f"{name}.jsonl").open() as f:
        return list(map(json.loads, f))


def pilot(name):
    for row in read(name):
        key = row["key"]
        if "invalid" in row["extras"]:
            print(key, "special validation failed", row["extras"]["invalid"])
            continue
        print(key, "evicted µs, hot µs, min savings (%) vs incumbent")
        a, b = [list(map(median, row[mode])) for mode in ("cold", "hot")]
        order = sorted(range(len(a) - 1), key=lambda j: max(a[j] / a[0], b[j] / b[0]))
        for i in order:
            spec = row["tests"][i]
            gain = 100 * min(1 - a[i] / a[0], 1 - b[i] / b[0])
            print(
                f"{i:2d} {a[i]:9.2f} {b[i]:9.2f} {gain:+6.2f}",
                spec.get("width", 0),
                spec.get("store_cache", 3),
                spec.get("fast_rne", 0),
            )
        print(f"repeat {a[-1]:.2f} {b[-1]:.2f}")


def comparisons(row, i):
    # Use the same conservative paired statistic and order gate as review.py.
    assert row["duplicate"] and row["specs"][0] == "vllm"
    assert row["errors"][i][0] < 0.003 and row["errors"][i][1] < 0.006
    refs = [
        0,
        -1,
        *[
            j
            for j, v in enumerate(row["specs"])
            if isinstance(v, dict) and v.get("kernel") not in CANDIDATES
        ],
    ]
    passes = []
    scores = []
    times = []
    labels = []
    for mode in ("stream", "warm"):
        drift = abs(1 - median(row[mode][-1]) / median(row[mode][0]))
        block = []
        for j in refs:
            q = compare(row, i, j, mode)
            gain = min(q["saved"], q["paired"])
            order = min(q["order1"], q["order2"])
            passes.append(
                gain >= max(0.02, 2 * drift)
                and order > 0
                and q["wins"] >= 0.75 * q["rounds"]
            )
            scores.append(gain)
            block.append(q["reference_us"])
            labels.append((mode, j, gain, q["wins"], order, drift))
        times.append((*block, q["candidate_us"]))
    return {
        "spec": row["specs"][i],
        "idx": i,
        "passed": all(passes),
        "score": min(scores),
        "times": times,
        "checks": labels,
    }


def rank(name, freeze, top):
    out = {}
    for row in read(name):
        key = row["route"]
        ranked = sorted(
            (
                comparisons(row, i)
                for i, v in enumerate(row["specs"])
                if isinstance(v, dict) and v.get("kernel") in CANDIDATES
            ),
            key=lambda r: (r["score"], -r["times"][0][-1]),
            reverse=True,
        )
        print(key, "evicted and hot µs, each stock, stock repeat, controls, candidate")
        for r in ranked[:top]:
            print(
                r["idx"],
                round(100 * r["score"], 2),
                r["passed"],
                *[[round(t, 2) for t in block] for block in r["times"]],
                r["spec"],
            )
        out[key] = [ranked[0]["spec"], *controls(key)]
    if freeze:
        write(freeze, out)


def held(names, export=None):
    records = []
    meta = []
    for name in names:
        meta.append(json.loads((ROOT / f"{name}.json").read_bytes()))
        records.append({r["route"]: r for r in read(name)})
    a, b = meta
    assert a["seed"] != b["seed"] and a["reverse"] != b["reverse"]
    for field in ("plan_hash", "plan", "device", "flydsl", "torch_version", "vllm"):
        assert a[field] == b[field]
    assert records[0].keys() == records[1].keys()
    plan = (ROOT / (a["plan"] + ".json")).read_bytes()
    assert hashlib.sha256(plan).hexdigest() == a["plan_hash"]
    configs = json.loads(plan)
    assert configs.keys() == records[0].keys()
    assert all(
        d["caller"] == "vllm" and d["duplicate"] and d["full"] and not d["skip_repeat"]
        for d in meta
    )
    passed = {}
    for key in records[0]:
        rows = [d[key] for d in records]
        # All measured cases here predate any vector-store deployment.
        # Keep verifying the exact original controls even after promotion.
        assert rows[0]["specs"] == rows[1]["specs"] == ["vllm", *configs[key]]
        assert configs[key][-1] == BASE[key][0]
        assert min(r["rounds"] for r in rows) >= 24
        (i,) = [
            i
            for i, v in enumerate(rows[0]["specs"])
            if isinstance(v, dict) and v["kernel"] in CANDIDATES
        ]
        data = [comparisons(row, i) for row in rows]
        assert not rows[0]["specs"][i].get("fast_rne", 0)
        if all(d["passed"] for d in data):
            passed[key] = [rows[0]["specs"][i]]
        refs = [
            (j, v["kernel"])
            for j, v in enumerate(rows[0]["specs"])
            if isinstance(v, dict) and j != i
        ]
        work = 2 * rows[0]["m"] * rows[0]["n"] * rows[0]["k"] / 1e6
        print(
            key,
            "PASS" if all(d["passed"] for d in data) else "FAILED",
            rows[0]["specs"][i],
            "controls",
            refs,
        )
        for j, mode in enumerate(("stream", "warm")):
            timings = list(map(mean, zip(*(r["times"][j] for r in data), strict=True)))
            ctrl = timings[0]
            active = timings[-1]
            print(
                mode,
                [round(t, 3) for t in timings],
                "stock",
                round(100 * (1 - active / ctrl), 2),
                "incumbent",
                round(100 * (1 - active / timings[-2]), 2),
                "TFLOP/s",
                round(work / active, 3),
            )
        for run, d in enumerate(data):
            print(
                "run",
                run,
                "min gain",
                round(100 * d["score"], 3),
                "checks",
                [
                    (
                        mode,
                        ref,
                        round(100 * gain, 2),
                        wins,
                        round(100 * order, 2),
                        round(100 * drift, 2),
                    )
                    for mode, ref, gain, wins, order, drift in d["checks"]
                ],
            )
    if export:
        write(export, passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--freeze")
    parser.add_argument("--export")
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args()
    if args.pilot:
        pilot(args.names[0])
    elif len(args.names) == 2:
        held(args.names, args.export)
    else:
        rank(args.names[0], args.freeze, args.top)
