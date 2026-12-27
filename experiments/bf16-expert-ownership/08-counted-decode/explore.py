"""Make a self-contained explorer of the recorded confirmation calls."""

import argparse
import gzip
import hashlib
import io
import json
import zipfile
from pathlib import Path
from statistics import geometric_mean, median

import numpy as np
from sample import participating_workers
from worker_probe import expected

HERE = Path(__file__).resolve().parent


def extract(report, observation):
    assert observation["source"] == report["sources"]["solution"]["sha256"]
    rows = []
    with zipfile.ZipFile(HERE / "fixtures.zip") as archive:
        for key, case in report["cases"].items():
            raw = archive.read("confirmation/" + key + ".npz")
            assert hashlib.sha256(raw).hexdigest() == case["route_sha256"]
            assigned = observation["tasks"]["confirmation/" + key]
            with np.load(io.BytesIO(raw)) as data:
                ids = data["topk_ids"]
                assert assigned == expected(ids)
                counts = np.bincount(ids.ravel(), minlength=256)
            assert counts.sum() == 512 and len(counts) == 256
            batches = int(((counts + 15) // 16).sum())
            assert batches == case["batches"] and case["m"] == 64
            workers = participating_workers(batches)
            times = [case["samples_us"][k] for k in ("solution", "07", "triton")]
            assert all(case["bitwise_equal_to_first"].values())
            rows.append(
                {
                    "layer": case["layer"],
                    "step": case["step"],
                    "counts": counts.tolist(),
                    "workers": workers,
                    "groups": [item[3] for item in assigned],
                    "tasks": batches,
                    "times": times,
                    "median": [median(x) for x in times],
                }
            )
    rows.sort(key=lambda x: x["layer"])
    assert [x["layer"] for x in rows] == list(range(40))
    return {
        "rows": rows,
        "ratios": [
            geometric_mean(r["median"][i] / r["median"][0] for r in rows)
            for i in (1, 2)
        ],
        "rounds": report["options"]["rounds"],
        "replays": report["options"]["repeats"],
        "device": report["arch"],
        "flydsl": report["flydsl"],
        "vllm": report["sources"]["triton"]["vllm"],
        "hash": report["sources"]["solution"]["sha256"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--observations",
        type=Path,
        default=HERE / "results/workers.json.gz",
        help="Workgroup assignments recorded by worker_probe.py",
    )
    p.add_argument(
        "--report",
        type=Path,
        help="Use a new confirmation JSON instead of the saved run",
    )
    args = p.parse_args()
    if args.report:
        r = json.loads(args.report.read_bytes())
    else:
        with gzip.open(HERE / "results/routes.json.gz") as f:
            r = json.load(f)["confirmation"]
    with gzip.open(args.observations) as f:
        observation = json.load(f)
    data = json.dumps(extract(r, observation), separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    template = (HERE / "explore-template.html").read_text()
    marker = '"__TRACE_DATA__"'
    assert template.count(marker) == 1
    args.output.write_text(template.replace(marker, data))
