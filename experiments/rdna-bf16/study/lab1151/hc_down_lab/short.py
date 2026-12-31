"""Select one parent strip_try finalist per width for held 80-layer rotation."""

import argparse
import csv
import json
from statistics import median

from .grid import ROOT, RUNS, read, records, route, save

WIDTHS = (16, 32, 64, 128, 256, 512)


def plan():
    previous = read("width_hold")
    current = json.loads((ROOT.parent / "rdna_linear/routes.json").read_bytes())
    result = {}
    metadata = []
    for case in map(json.loads, (RUNS / "strip_try.jsonl").open()):
        m = case["m"]
        if m not in WIDTHS:
            continue
        assert case["id"] == 155 and case["route"] == route(m)
        key = case["route"]
        controls = {r["group"]: r for r in case["results"] if r["spec"] == "vllm"}
        scores = []
        for rec in case["results"]:
            spec = rec["spec"]
            if (
                not isinstance(spec, dict)
                or spec["kernel"] != "strip_down"
                or rec["rel_l2"] >= 0.003
            ):
                continue
            ctl = controls[rec["group"]]
            ratio = 1 - rec["us"] / ctl["us"]
            paired = median(
                1 - x / y for x, y in zip(rec["samples"], ctl["samples"], strict=True)
            )
            scores.append((100 * min(paired, ratio), rec["us"], ctl["us"], spec))
        gain, us, stock, candidate = max(
            scores, key=lambda score: (score[0], -score[1])
        )
        if m == 256:
            baseline = previous[key]["candidate"]
        elif m == 512:
            baseline = previous[key]["current"]
        else:
            baseline = current[key]
        assert key not in result and candidate != baseline
        result[key] = {"current": baseline, "candidate": candidate}
        metadata.append(
            {
                "m": m,
                "source": "strip_try",
                "stock_us": stock,
                "trial_us": us,
                "saved_pct": gain,
                "spec": json.dumps(candidate, sort_keys=True),
            }
        )
        print(m, baseline["kernel"], candidate)
    assert sorted(int(key.split("/")[1]) for key in result) == list(WIDTHS)
    save("short_hold", result)
    save("short_raw", {k: [v["current"], v["candidate"]] for k, v in result.items()})
    records("short_sources", metadata)


def inspect():
    from lab1151 import isa

    from . import strip_down as direct
    from .isa import coverage

    assert (ROOT / "strip_package/strip_down.py").read_bytes() == (
        ROOT.parent / "rdna_linear/strip_down.py"
    ).read_bytes()
    isa.main([ROOT / "short_raw.json"], ROOT / "short_isa.csv")
    with (ROOT / "short_isa.csv").open() as f:
        metadata = list(csv.DictReader(f))
    with (RUNS / "isa_strip_try.csv").open() as f:
        original = {(r["key"], r["spec"]): r for r in csv.DictReader(f)}
    rows = []
    choices = read("short_hold")
    assert len(metadata) == 2 * len(choices)
    for r in metadata:
        assert r["part"] == "0" and not any(
            int(r[k])
            for k in (
                "scratch",
                "private_segment_fixed_size",
                "sgpr_spill_count",
                "vgpr_spill_count",
            )
        )
        spec = json.loads(r["spec"])
        if spec != choices[r["key"]]["candidate"]:
            assert spec == choices[r["key"]]["current"]
            continue
        source = original[r["key"], r["spec"]]
        assert all(v == source[k] for k, v in r.items() if k != "table")
        m = int(r["key"].split("/")[1])
        cfg = direct.Config(**{k: v for k, v in spec.items() if k != "kernel"})
        fields = {
            k: v for k, v in r.items() if k not in ("table", "part", "key", "spec")
        }
        rows.append({"m": m, **spec, **fields, **coverage(m, cfg), "spills": 0})
    assert len(rows) == len(choices)
    records("short_strip_isa", rows)
    print(
        len(rows),
        "matched candidate digests and",
        len(metadata),
        "scratch-free binaries",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--offline", action="store_true")
    if p.parse_args().offline:
        inspect()
    else:
        plan()
