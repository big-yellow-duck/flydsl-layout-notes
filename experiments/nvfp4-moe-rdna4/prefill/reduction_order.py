"""Test whether a win persists when identical HIP graphs are recaptured."""

import argparse
from pathlib import Path
from statistics import median

import torch
from common import append, device, digest, load, matched_inputs
from compare import samples
from confirm import decisions
from late_rows import RECORD, ROOT, anchors
from outcomes import col, save
from positions import control
from records import materialize
from report import percentile
from tune import restore, rows, variants

CASE = "Gemma4", 8192
TABLES = ("adjacent", "rescaled", "reordered")
CAPTURES = 6
ROUNDS = 12
TIME_US = 10500


def plans(history):
    result = {}
    for name in TABLES:
        p = decisions(history[name])[CASE][1]
        assert (p[1][5] >> 21) & 63 == 11 and control(p)
        result[name + "_parallel"] = p
        result[name + "_serial"] = control(p)
    finish = anchors()[CASE]
    assert not control(finish) and all((t[6] >> 144) & 15 for t in finish[:2])
    result["fused"] = finish
    assert len(set(result.values())) == 7
    return result


def manifest(history, studies, source):
    return {
        "driver": digest(__file__),
        "source": digest(source),
        "tables": {name: digest(history[name]) for name in TABLES},
        "anchor": digest(studies[RECORD]),
        "captures": CAPTURES,
        "rounds": ROUNDS,
        "time_us": TIME_US,
        "mib": 256,
    }


@torch.inference_mode()
def time_graphs(source, path, meta, variants_by_name):
    if path.exists():
        raise FileExistsError(path)
    header = {**meta, "device": device()}
    assert header["device"]["rocr"] == "1" and header["device"]["pci_bus"] == 114
    append(path, header)
    module = load(source)
    case = matched_inputs(*CASE, mib=meta["mib"])
    assert len(case[1]) == 1
    group = list(variants_by_name.values())
    for index in range(len(group)):
        # Each plan takes each place in the capture order once. Within the
        # batch the output and matching scratch tensors are shared.
        order = group[index:] + group[:index]
        test = variants(module, *CASE, case, order, ROUNDS, TIME_US, captures=CAPTURES)
        assert len(test["runs"]) == len(group) and all("us" in v for v in test["runs"])
        test["rotation"] = index
        append(path, test)


def summarize(path, meta, variants_by_name):
    data = rows(path)
    header = next(data)
    actual = header.pop("device")
    assert actual["rocr"] == "1" and actual["pci_bus"] == 114 and header == meta
    group = list(variants_by_name.values())
    times = {plan: [] for plan in group}
    ref = samples(*CASE)
    for index, r in zip(range(len(group)), data, strict=True):
        assert (
            (r["model"], r["m"]) == CASE and r["copies"] == 1 and r["rotation"] == index
        )
        assert r["counts"] == ref["counts"] and r["seed"] == ref["seed"]
        for p, v in zip(group[index:] + group[:index], r["runs"], strict=True):
            assert p == restore(v["plan"]) and 0 <= v["check"]["relative_l2"] < 0.002
            a = v["us"]
            assert len(a) == ROUNDS * CAPTURES and min(a) > 0
            times[p].extend(median(a[j::CAPTURES]) for j in range(CAPTURES))
    fused = times[variants_by_name["fused"]]
    for name, plan in variants_by_name.items():
        x = times[plan]
        yield {
            "implementation": name,
            "captures": len(x),
            "min_us": col(min(x)),
            "p50_us": col(median(x)),
            "p90_us": col(percentile(x, 0.9)),
            "max_us": col(max(x)),
            "span_pct": col((max(x) / min(x) - 1) * 100),
            "faster_than_fused": sum(a < b for a, b in zip(x, fused, strict=True))
            if x is not fused
            else "",
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source", type=Path, help="Projection prototype used for the captures"
    )
    p.add_argument("--measure", type=Path, help="Time new graphs and write this file")
    p.add_argument("--input", type=Path, help="Read the existing file instead")
    p.add_argument(
        "--out", type=Path, help="Write reduction_order.csv to this directory"
    )
    args = p.parse_args()
    if args.measure and (args.input or not args.source):
        p.error("--measure needs --source and is exclusive with --input")
    with (
        materialize() as (history, _),
        materialize(ROOT / "results") as (studies, tree),
    ):
        source = args.source or tree / "prototypes" / "rolling.py"
        path = (
            args.measure
            or args.input
            or tree / "observations" / "reduction-order.jsonl"
        )
        meta = manifest(history, studies, source)
        registered = plans(history)
        if args.measure:
            time_graphs(source, path, meta, registered)
        stats = list(summarize(path, meta, registered))
        save(args.out, "reduction_order.csv", stats)
        for row in stats:
            print(row["implementation"], row["p50_us"], row["span_pct"])


if __name__ == "__main__":
    main()
