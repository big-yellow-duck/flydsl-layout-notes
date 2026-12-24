"""Rebuild useful roofline, row utilization and traffic diagnostics on CPU."""

import argparse
import csv
import gzip
import hashlib
import io
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import median

from chart import chart

HERE = Path(__file__).resolve().parent
PREPARED = HERE.parent / "nvfp4-moe-prepared"
LESSON = (
    HERE.parents[1]
    / "lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/11-integrated-dispatch/solution.py"
)
TRACES = HERE.parent / "qwen4-bf16-comparison/routing/replays/queue1"
METRICS = ("FETCH_SIZE", "WRITE_SIZE")
FILES = ("calibration", "dot", "layer", "neighbors", "sensitivity")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(folder):
    doc = {name: json.loads((folder / f"{name}.json").read_text()) for name in FILES}
    layer = doc["layer"]
    for metric in METRICS:
        prof = json.loads((folder / f"{metric}.json").read_text())
        assert prof == {
            **layer,
            "cases": [
                {k: v for k, v in c.items() if k != "us"} for c in layer["cases"]
            ],
        }
        with (folder / metric / "roof_counter_collection.csv").open() as f:
            raw = list(csv.DictReader(f))
        raw.sort(key=lambda r: int(r["Dispatch_Id"]))
        assert len({row["Dispatch_Id"] for row in raw}) == len(raw)
        assert all(row["Counter_Name"] == metric for row in raw)
        doc[metric] = [
            {
                "kernel": r["Kernel_Name"],
                "grid": int(r["Grid_Size"]),
                "kib": float(r["Counter_Value"]),
                "ns": int(r["End_Timestamp"]) - int(r["Start_Timestamp"]),
            }
            for r in raw
        ]
    return doc


def check(values, n):
    assert len(values) == n and all(isfinite(x) and x > 0 for x in values)
    return median(values)


def limits(doc):
    for name in FILES:
        assert doc[name]["device"] == doc["layer"]["device"]
        if name != "layer":
            src = "calibrate" if name == "calibration" else name
            assert doc[name]["source"] == digest(HERE / f"{src}.py")
    assert doc["layer"]["sources"] == {
        p.name: digest(p)
        for p in (
            LESSON,
            HERE / "measure_layer.py",
            PREPARED / "common.py",
            PREPARED / "layer.py",
        )
    }
    cal = doc["calibration"]
    for row in cal["read"]:
        assert row["gbps"] == row["mib"] * 2**20 / check(row["us"], 13) / 1000
    for row in cal["compute"]:
        assert row["tflops"] == 2 * row["n"] ** 3 / check(row["us"], 13) / 1e6
    for row in doc["dot"]["dot"]:
        assert (
            row["tflops"]
            == 4 * row["lanes"] * row["acc"] * row["iters"] / check(row["us"], 13) / 1e6
        )
    return (
        max(x["gbps"] for x in cal["read"]),
        max(x["tflops"] for x in cal["compute"]),
        max(x["tflops"] for x in doc["dot"]["dot"]),
    )


def ops(c):
    t, h, e, i, s = c["shape"]
    sizes = [x for x in c["counts"] if x]
    r = t * s
    u = len(sizes)
    assert sum(sizes) == r and len(c["counts"]) == e and min(sizes) > 0
    assert c["copies"] == ceil((64 * 2**20) / (u * 3 * h * i * 9 // 16))
    sch = c["schedule"]
    # Count projection rows, including the clamped lanes whose stores are masked.
    tiles = lambda height: sum(ceil(x / height) for x in sizes)
    if sch in ("DIRECT", "STRIPS"):
        gate = down = small = dot_gate = r
        dot_down = r
    else:
        dot_down = small = dot_gate = 0
        if sch == "BATCHED":
            assert c["total"] == [tiles(16), r, tiles(4)]
            gate = dot_gate = tiles(4) * 4
            small = r
            down = tiles(16) * 16
        elif sch == "MIXED":
            light = [x for x in sizes if x <= 4]
            heavy = tiles(16) - len(light)
            assert c["total"] == [heavy, r, len(light)]
            small = sum(light)
            dot_gate = len(light) * 4
            gate = heavy * 16 + dot_gate
            down = tiles(16) * 16
        elif sch == "MEDIUM":
            assert c["total"] == [tiles(32), r]
            gate = down = tiles(32) * 32
        else:
            assert sch == "LONG"
            short = sum(0 < x % 64 <= 32 for x in sizes)
            assert c["total"] == [tiles(64) - short, r, tiles(96), short]
            # One 48-row wave band can skip the final 96-row tile.
            gate = tiles(48) * 48
            down = tiles(32) * 32
    assert h % 64 == i % 64 == 0
    unit = 2 * h * i
    useful = 3 * unit * r
    dot = unit * (2 * small + dot_down)
    issued = unit * (2 * gate + down)
    issued_dot = unit * (2 * dot_gate + dot_down)
    payload = 3 * h * i * u * 9 // 16 + 4 * t * h + 8 * r + 8 * u
    return useful, dot, issued, issued_dot, payload, gate, down


def kernels(c):
    t, _, e, _, s = c["shape"]
    sch = c["schedule"]
    if sch in ("DIRECT", "STRIPS"):
        return ["palette", "dot", "dot", "direct_reduce"]
    head = (
        ["clear", "count", "index", "scatter"]
        if t * s > 1024 or e >= 1024 or sch == "LONG"
        else ["schedule"]
    )
    return (
        head
        + ["palette"]
        + {
            "BATCHED": ["dot", "wave"],
            "MIXED": ["wave", "dot", "wave"],
            "MEDIUM": ["wave", "wave"],
            "LONG": ["cooperative"] * 3,
        }[sch]
        + ["moe_nvfp4"]
    )


def counters(c, streams):
    order = kernels(c)
    start = order.index("palette") + 1
    stop = start + (2 if c["schedule"] == "MIXED" else 1)
    gate = slice(start, stop)
    down = slice(stop, -1)
    durations = []
    data = {}
    grids = []
    for metric in METRICS:
        probes = []
        for _ in range(3):
            rows = [next(streams[metric]) for _ in order]
            assert all(
                row["kernel"].startswith("_" + key + "_")
                for key, row in zip(order, rows, strict=True)
            )
            grids.append([x["grid"] for x in rows])
            probes.append([x["kib"] * 1024 for x in rows])
            durations.append([x["ns"] for x in rows])
        for name, span in (("", slice(None)), ("gate_", gate), ("down_", down)):
            suffix = "read_mb" if metric == "FETCH_SIZE" else "write_mb"
            data[name + suffix] = median(sum(probe[span]) for probe in probes) / 1e6
    assert all(g == grids[0] for g in grids)
    for name, span in (
        ("gate", gate),
        ("down", down),
        ("setup", slice(None, start)),
        ("reduce", slice(-1, None)),
    ):
        data[name + "_pct"] = median(100 * sum(d[span]) / sum(d) for d in durations)
    return data


def analyze(doc):
    bw, dense, pair = limits(doc)
    streams = {key: iter(doc[key]) for key in METRICS}
    records = []
    cases = doc["layer"]["cases"]
    assert len(cases) == len({(c["model"], c["shape"][0]) for c in cases}) == 18
    traces = {digest(path) for path in TRACES.glob("*.npz")}
    for c in cases:
        if c["model"] == "Qwen4":
            assert c["trace"] in traces
        t, _h, e, _i, s = c["shape"]
        f, dot, padded, padded_dot, b, gate, down = ops(c)
        us = check(c["us"], 21)
        memory = b / bw / 1e3
        compute = (dot / pair + (f - dot) / dense) / 1e6
        executed = (padded_dot / pair + (padded - padded_dot) / dense) / 1e6
        roof = max(memory, compute)
        profile = counters(c, streams)
        traffic = (profile["read_mb"] + profile["write_mb"]) * 1e6
        records.append(
            {
                "model": c["model"],
                "t": t,
                "schedule": c["schedule"],
                "active": e - c["counts"].count(0),
                "max_routes": max(c["counts"]),
                "us": us,
                "p10_us": sorted(c["us"])[2],
                "p90_us": sorted(c["us"])[18],
                "gflop": f / 1e9,
                "payload_mb": b / 1e6,
                "ai": f / b,
                "tflops": f / us / 1e6,
                "min_memory_us": memory,
                "min_compute_us": compute,
                "roof_tflops": f / roof / 1e6,
                "roof_pct": 100 * roof / us,
                "payload_gbps": b / us / 1e3,
                "gate_fill_pct": 100 * t * s / gate,
                "down_fill_pct": 100 * t * s / down,
                "useful_pct": 100 * f / padded,
                "issued_compute_pct": 100 * executed / us,
                "request_ratio": traffic / b,
                "request_ai": f / traffic,
                **profile,
            }
        )
    for stream in streams.values():
        assert next(stream, None) is None
    compare = []
    for name in ("neighbors", "sensitivity"):
        assert doc[name]["lesson"] == digest(LESSON)
        for c in doc[name]["cases"]:
            assert c["trace"] in traces
            selected = c["selected"]
            a = c["us"][selected]
            for other, b in c["us"].items():
                if other == selected:
                    continue
                base = check(a, 24)
                alt = check(b, 24)
                compare.append(
                    {
                        "t": c["t"],
                        "run": c.get("routing", "initial"),
                        "selected": selected,
                        "other": other,
                        "selected_us": base,
                        "other_us": alt,
                        "saved_pct": 100 * (1 - alt / base),
                        "other_wins": sum(x > y for x, y in zip(a, b, strict=True)),
                        "max_abs": c["max_error"][other],
                    }
                )
    assert len(compare) == 11
    return records, compare


def format_csv(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {k: f"{v:.5f}" if isinstance(v, float) else v for k, v in row.items()}
        )
    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    source = args.out / "measurements.json.gz"
    if args.collect:
        args.out.mkdir(parents=True, exist_ok=True)
        data = collect(args.collect)
    else:
        data = json.loads(gzip.decompress(source.read_bytes()))
    rows, compare = analyze(data)
    if args.collect:
        source.write_bytes(gzip.compress(json.dumps(data).encode(), mtime=0))
    print("References (GB/s, BF16 TFLOP/s, dot TFLOP/s)", limits(data))
    for name, body in (
        ("roofline.csv", format_csv(rows)),
        ("roofline.svg", chart(rows, limits(data))),
        ("schedules.csv", format_csv(compare)),
    ):
        path = args.out / name
        if args.collect:
            path.write_text(body)
        else:
            assert path.read_text() == body
    print(
        "Verified", len(rows), "layer cases and", len(compare), "schedule comparisons"
    )


if __name__ == "__main__":
    main()
