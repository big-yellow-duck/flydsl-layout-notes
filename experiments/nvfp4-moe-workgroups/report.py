"""Verify the paired graph samples, worklists and device counters without a GPU."""

import argparse
import csv
import gzip
import io
import json
import math
from pathlib import Path
from statistics import median

from grid import HERE, TRACES, resolve
from variants import BASE, MEASURED, history, sha, source

RESULTS = HERE / "results"
STAGES = ("gate", "down", "reduce")
TAGS = ("11", "12")
CODE = {k: sha(p.read_bytes()) for k, p in zip(TAGS, (BASE, MEASURED), strict=True)}
SIGNATURE = ("case", "model", "shape", "seed", "trace", "totals", "counts", "schedule")


def read(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as f:
        return json.load(f)


def packets(folder, metric):
    path = folder / metric / "counter_counter_collection.csv"
    items = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            key = int(row["Dispatch_Id"])
            packet = items.setdefault(
                key,
                {
                    "kernel": row["Kernel_Name"],
                    "grid": int(row["Grid_Size"]),
                    "threads": int(row["Workgroup_Size"]),
                    "vgprs": int(row["VGPR_Count"]),
                    "lds": int(row["LDS_Block_Size"]),
                    "scratch": int(row["Scratch_Size"]),
                },
            )
            assert row["Counter_Name"] not in packet
            packet[row["Counter_Name"]] = float(row["Counter_Value"])
    return [items[k] for k in sorted(items)]


def collect(folder):
    doc = {k: read(folder / (k + ".json")) for k in ("layer", *STAGES, "checks")}
    # Keep the original measured device ceiling when replaying the same study.
    calibration = RESULTS / "measurements.json.gz"
    if not calibration.is_file():
        calibration = HERE.parent / "nvfp4-moe-roofline/results/measurements.json.gz"
    roof = read(calibration)["calibration"]
    doc["calibration"] = {k: roof[k] for k in ("read", "compute", "device")}
    counters = read(folder / "FETCH_SIZE.meta.json")
    assert counters == read(folder / "WRITE_SIZE.meta.json")
    doc["profile"] = counters
    for metric in ("FETCH_SIZE", "WRITE_SIZE"):
        doc[metric] = packets(folder, metric)
    return doc


def predict(c, tag):
    t, _h, e, _i, k = c["shape"]
    counts = c["counts"]
    assert len(counts) == e and min(counts) >= 0 and sum(counts) == t * k

    def blocks(rows):
        return sum(math.ceil(v / rows) for v in counts)

    if c["schedule"] == "MEDIUM":
        bm = 32 if tag == "11" else 48
        # Each wave visits one set of panels. Only the new wave can round
        # the last descriptor down to fewer 16-row bands.
        entries = blocks(bm)
        expected = [entries, t * k]
        gate = down = 32 * entries if tag == "11" else 16 * blocks(16)
    else:
        assert c["schedule"] == "LONG"
        bm = 128 if tag == "12" and t * k <= 128 * e else 96
        band = 32 if bm == 128 else 48
        entries = blocks(bm)
        short = sum(0 < v % 64 <= 32 for v in counts)
        expected = [blocks(64) - short, t * k, entries, short]
        gate = band * blocks(band)
        down = 32 * blocks(32)
    assert expected == c["totals"][tag], (tag, c["case"], expected, c["totals"])
    return bm, entries, gate, down


def timings(doc):
    layer = doc["layer"]
    cases = {c["case"]: c for c in layer["cases"]}
    assert list(cases) == list(resolve(["all"])) and len(layer["cases"]) == 47
    assert sum(c["schedule"] == "MEDIUM" for c in cases.values()) == 13
    checks = doc["checks"]
    assert checks["candidate"] == CODE["12"] and checks["base"] == CODE["11"]
    assert checks["environment"] == layer["environment"] and checks["rebase"]
    assert len(checks["tests"]) == 20
    assert all(len(t["reference_max_abs"]) == 6 for t in checks["tests"])
    out = []
    for name in ("layer", *STAGES):
        sample = doc[name]
        assert sample["stage"] == (None if name == "layer" else name)
        assert sample["environment"] == layer["environment"]
        assert sample["sources"] == CODE and sample["lesson"] == CODE["11"]
        assert sample["base"] == "11" and not sample["quick"]
        assert sample["share_work"] == (name == "layer")
        assert sample["rounds"] == (40 if name == "layer" else 36)
        for c in sample["cases"]:
            key = c["case"]
            assert all(c[item] == cases[key][item] for item in SIGNATURE)
            if c["trace"]:
                assert sha((TRACES / (key + ".npz")).read_bytes()) == c["trace"]
            for tag in TAGS:
                assert c["errors"][tag] == [0.0] * 3
                assert len(c["us"][tag]) == sample["rounds"]
                assert all(math.isfinite(v) and v > 0 for v in c["us"][tag])
            a, b = (c["us"][tag] for tag in TAGS)
            old, new = median(a), median(b)
            wins = sum(y < x for x, y in zip(a, b, strict=True))
            if name == "layer":
                assert wins > len(a) / 2 and new < old, (key, old, new, wins)
            out.append(
                {
                    "stage": name,
                    "case": key,
                    "model": c["model"],
                    "t": c["shape"][0],
                    "schedule": c["schedule"],
                    "old_us": old,
                    "new_us": new,
                    "saved_pct": 100 * (1 - new / old),
                    "speedup": old / new,
                    "wins": wins,
                    "rounds": len(a),
                }
            )
    return cases, out


def roofline(doc, cases):
    cal = doc["calibration"]
    assert cal["device"] == doc["layer"]["environment"]
    for row in cal["read"]:
        assert row["gbps"] == row["mib"] * 2**20 / median(row["us"]) / 1000
    for row in cal["compute"]:
        assert row["tflops"] == 2 * row["n"] ** 3 / median(row["us"]) / 1e6
    stream = max(row["gbps"] for row in cal["read"])
    compute = max(row["tflops"] for row in cal["compute"])
    rows = []
    for key, c in cases.items():
        t, h, e, i, k = c["shape"]
        assert h % 64 == i % 64 == 0
        r = t * k
        active = e - c["counts"].count(0)
        payload = 3 * h * i * active * 9 // 16 + 4 * t * h + 8 * r + 8 * active
        useful = 6 * r * h * i
        bound = min(compute, stream * useful / payload / 1000)
        for tag in TAGS:
            bm, entries, gate, down = predict(c, tag)
            rate = useful / median(c["us"][tag]) / 1e6
            rows.append(
                {
                    "case": key,
                    "variant": tag,
                    "t": t,
                    "routes": r,
                    "experts": active,
                    "gate_tile": bm,
                    "gate_entries": entries,
                    "gate_rows": gate,
                    "down_rows": down,
                    "useful_math_pct": 300 * r / (2 * gate + down),
                    "tflops": rate,
                    "roof_tflops": bound,
                    "roof_pct": 100 * rate / bound,
                }
            )
    return rows


def counters(doc, cases):
    meta = doc["profile"]
    assert (
        meta["sources"] == CODE and meta["environment"] == doc["layer"]["environment"]
    )
    fetch = iter(doc["FETCH_SIZE"])
    write = iter(doc["WRITE_SIZE"])
    rows = []
    for item in meta["records"]:
        key = item["case"]
        tag = item["variant"]
        c = cases[key]
        assert all(item[k] == c[k] for k in ("schedule", "seed", "shape", "trace"))
        assert item["totals"] == c["totals"][tag]
        long = item["schedule"] == "LONG"
        kind = "cooperative" if long else "wave"
        names = ["clear", "count", "index", "scatter", "palette", kind, kind]
        labels = ["clear", "count", "index", "scatter", "palette", "gate", "down"]
        if long:
            names.append(kind)
            labels.append("tail_down")
        names.append("moe_nvfp4")
        labels.append("reduce")
        fields = ["grid", "threads", "vgprs", "lds", "scratch"]
        samples = {label: [] for label in labels}
        for _ in range(3):
            for name, label in zip(names, labels, strict=True):
                f, w = next(fetch), next(write)
                assert f["kernel"] == w["kernel"] and f["kernel"].startswith(
                    "_" + name + "_"
                )
                assert all(f[k] == w[k] for k in fields)
                samples[label].append(
                    {
                        **{k: f[k] for k in fields},
                        "read_mb": f["FETCH_SIZE"] * 1024 / 1e6,
                        "write_mb": w["WRITE_SIZE"] * 1024 / 1e6,
                        "waves": f["SQ_WAVES_sum"],
                        "instructions": f["SQ_INSTS_ALL_sum"],
                    }
                )
        for label, values in samples.items():
            assert all(len({v[k] for v in values}) == 1 for k in fields)
            rows.append(
                {
                    "case": key,
                    "variant": tag,
                    "kernel": label,
                    **{k: median(v[k] for v in values) for k in values[0]},
                }
            )
    assert next(fetch, None) is None and next(write, None) is None
    return rows


def windows():
    """Require direct paired wins against the eight-group control."""
    trials = history()["runs"]
    result = []
    for scope in ("layer", "down"):
        run = trials["q3_" + scope]
        assert len(run["cases"]) == 6 and run["rounds"] == 36
        for c in sorted(run["cases"], key=lambda row: row["shape"][0]):
            assert c["shape"][3] == 768 and c["schedule"] == "MEDIUM"
            a, b = (c["us"][tag] for tag in ("wide768", "window768"))
            assert c["errors"]["window768"] == [0.0] * 3
            wins = sum(y < x for x, y in zip(a, b, strict=True))
            assert median(b) < median(a) and wins > len(a) / 2
            result.append(
                {
                    "scope": scope,
                    "t": c["shape"][0],
                    "wide_us": median(a),
                    "narrow_us": median(b),
                    "saved_pct": 100 * (1 - median(b) / median(a)),
                    "wins": wins,
                    "rounds": len(a),
                }
            )
    return result


def csv_string(rows):
    output = io.StringIO()
    writer = csv.DictWriter(output, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {k: f"{v:.5f}" if type(v) is float else v for k, v in row.items()}
        )
    return output.getvalue()


def explorer(cases, tables):
    """Keep the offline chart and the timing tables on the same data."""
    summaries = {row["case"]: row for row in tables["layer"]}
    stats = {(row["case"], row["variant"]): row for row in tables["roofline"]}
    rows = []
    for key, c in cases.items():
        row = summaries[key]
        samples = [[round(v / 1000, 5) for v in c["us"][tag]] for tag in TAGS]
        metrics = [
            [round(stats[key, tag][k], 2) for tag in TAGS]
            for k in ("tflops", "useful_math_pct", "roof_pct")
        ]
        rows.append(
            {
                "key": key,
                "model": c["model"],
                "schedule": c["schedule"],
                "shape": c["shape"],
                "ms": [round(row[k] / 1000, 5) for k in ("old_us", "new_us")],
                "saved": round(row["saved_pct"], 4),
                "wins": row["wins"],
                "pairs": samples,
                "metrics": metrics,
                "stage": {
                    v["stage"]: [round(v["saved_pct"], 2), v["wins"], v["rounds"]]
                    for v in tables["stages"]
                    if v["case"] == key
                },
            }
        )
    return json.dumps(rows, separators=(",", ":")).replace("<", r"\u003c")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--history", action="store_true")
    args = parser.parse_args()
    file = args.out / "measurements.json.gz"
    data = collect(args.collect) if args.collect else read(file)
    cases, times = timings(data)
    tables = {
        "layer": [r for r in times if r["stage"] == "layer"],
        "stages": [r for r in times if r["stage"] != "layer"],
        "roofline": roofline(data, cases),
        "counters": counters(data, cases),
        "windows": windows(),
    }
    if args.collect:
        args.out.mkdir(parents=True, exist_ok=True)
        file.write_bytes(
            gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0)
        )
    for name, rows in tables.items():
        path = args.out / (name + ".csv")
        text = csv_string(rows)
        if args.collect:
            path.write_text(text)
        assert text == path.read_text(), path
    page = HERE / "explore.html"
    start = '<script type="application/json" id="cases">'
    before, rest = page.read_text().split(start)
    _, after = rest.split("</script>", 1)
    html = before + start + explorer(cases, tables) + "</script>" + after
    if args.collect and args.out.resolve() == RESULTS.resolve():
        page.write_text(html)
    if args.out.resolve() == RESULTS.resolve():
        assert page.read_text() == html
    for label in ("MEDIUM", "LONG", "all"):
        group = [r for r in tables["layer"] if label in (r["schedule"], "all")]
        gains = [r["saved_pct"] for r in group]
        print(
            label,
            len(group),
            f"min {min(gains):.2f}% median {median(gains):.2f}% max {max(gains):.2f}%",
            sum(r["wins"] for r in group),
            "paired wins",
        )
    if args.history:
        book = history()
        for run in book["runs"].values():
            assert run["lesson"] == CODE["11"]
            for label, digest in run["sources"].items():
                assert sha(source(label).encode()) == digest
            for c in run["cases"]:
                assert set(c["us"]) == set(run["sources"])
                assert all(len(v) == run["rounds"] for v in c["us"].values())
        print(len(book["patches"]), "experiments recovered with matching source hashes")


if __name__ == "__main__":
    main()
