"""Read both rocprofv3 passes in submission order and check launch geometry."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from report import HERE

FIELDS = {
    "grid": "Grid_Size",
    "threads": "Workgroup_Size",
    "vgprs": "VGPR_Count",
    "lds": "LDS_Block_Size",
    "scratch": "Scratch_Size",
}


def read(folder, metric):
    packets = {}
    with (folder / metric / "counter_counter_collection.csv").open() as f:
        for r in csv.DictReader(f):
            key = int(r["Dispatch_Id"])
            p = packets.setdefault(
                key,
                {
                    "kernel": r["Kernel_Name"],
                    **{k: int(r[v]) for k, v in FIELDS.items()},
                    "ns": int(r["End_Timestamp"]) - int(r["Start_Timestamp"]),
                },
            )
            assert r["Counter_Name"] not in p and p["ns"] > 0
            p[r["Counter_Name"]] = float(r["Counter_Value"])
    return [packets[i] for i in sorted(packets)]


def sequence(schedule, m, e, k, gate_rows=None, wave_tail=False):
    if schedule in ("DIRECT", "STRIPS"):
        return [
            ("palette", "palette"),
            ("gate", "dot"),
            ("down", "dot"),
            ("reduce", "direct_reduce"),
        ]
    global_list = m * k > 1024 or e >= 1024 or schedule == "LONG"
    work = ["clear", "count", "index", "scatter"] if global_list else ["schedule"]
    projections = {
        "BATCHED": [("gate", "dot"), ("down", "wave")],
        "MIXED": [("gate", "wave"), ("light", "dot"), ("down", "wave")],
        "MEDIUM": [("gate", "wave"), ("down", "wave")],
        "LONG": [
            ("gate", "wave" if gate_rows == 48 else "cooperative"),
            ("down", "cooperative"),
            ("tail", "cooperative"),
        ],
    }
    if wave_tail:
        assert schedule == "LONG" and gate_rows > 48
        projections["LONG"].insert(1, ("short_gate", "wave"))
    return (
        [(n, n) for n in work + ["palette"]]
        + projections[schedule]
        + [("reduce", "moe_nvfp4")]
    )


def collect(folder):
    payload = json.loads((folder / "FETCH_SIZE.json").read_text())
    assert payload == json.loads((folder / "WRITE_SIZE.json").read_text())
    for metric in ("FETCH_SIZE", "WRITE_SIZE"):
        payload[metric] = read(folder, metric)
    return payload


def summarize(data):
    _, *cases = map(json.loads, (HERE / "samples.jsonl").read_text().splitlines())
    shapes = {c["model"]: c["shape"] for c in cases}
    rows = []
    fetch = iter(data["FETCH_SIZE"])
    write = iter(data["WRITE_SIZE"])
    for model, m, variant, schedule, *gate in data["records"]:
        _, _, e, k = shapes[model]
        order = sequence(schedule, m, e, k, *gate)
        kernels = defaultdict(list)
        for _ in range(3):
            for stage, name in order:
                f, w = next(fetch), next(write)
                assert (
                    f["kernel"].startswith("_" + name + "_")
                    and f["kernel"] == w["kernel"]
                ), (model, m, variant, f["kernel"], name)
                assert all(f[key] == w[key] for key in FIELDS)
                kernels[stage].append(
                    {
                        **{key: f[key] for key in FIELDS},
                        "read_mb": f["FETCH_SIZE"] * 1024 / 1e6,
                        "write_mb": w["WRITE_SIZE"] * 1024 / 1e6,
                        "waves": f["SQ_WAVES_sum"],
                        "instructions": f["SQ_INSTS_ALL_sum"],
                        "fetch_us": f["ns"] / 1e3,
                        "write_us": w["ns"] / 1e3,
                    }
                )
        for stage, values in kernels.items():
            assert all(len({v[key] for v in values}) == 1 for key in FIELDS)
            rows.append(
                {
                    "model": model,
                    "m": m,
                    "variant": variant,
                    "schedule": schedule,
                    "stage": stage,
                    **{key: median(v[key] for v in values) for key in values[0]},
                }
            )
    assert next(fetch, None) is next(write, None) is None
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--collect", type=Path)
    args = parser.parse_args()
    if args.collect:
        doc = collect(args.collect)
        with gzip.open(args.file, "wt") as f:
            json.dump(doc, f, separators=(",", ":"))
    with gzip.open(args.file, "rt") as f:
        rows = summarize(json.load(f))
    with args.file.with_suffix(".csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "kernels,", sum(bool(r["scratch"]) for r in rows), "with scratch")
