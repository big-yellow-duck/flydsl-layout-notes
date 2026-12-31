"""Verify capture provenance and summarize only observed FULL decode rows.

Stock and ordered policy reproducibility, against-policy agreement and
fresh-process capture-order agreement are distinct comparisons.
"""

import argparse
import csv
import io
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
VOCAB = 248320


def read(tag, extended=False):
    rows = list(map(json.loads, (HERE / (tag + ".jsonl")).read_text().splitlines()))
    assert rows[-1]["stage"] == "complete"
    opts = rows[0]
    assert opts["stage"] == "options" and opts["args"]["tag"] == tag
    files = opts.get(
        "files", {"check.py": opts.get("source"), "plan.json": opts.get("plan")}
    )
    for name, digest in files.items():
        assert sha256((HERE / name).read_bytes()).hexdigest() == digest, name
    (ready,) = [r for r in rows if r["stage"] == "ready"]
    assert ready["cache"] == "bfloat16" and ready["mode"] == "FULL_AND_PIECEWISE"
    assert ready.get("dtype", ready.get("model_dtype")) == "torch.bfloat16"
    assert ready["qsa"] == "qsa_sparse_paged_attention"
    (schedule,) = [r for r in rows if r["stage"] == "capture_plan"]
    assert schedule["activation"] == "hip"
    batches = sorted(opts["args"]["batches"])
    assert sorted(schedule["rows"]) == batches
    records = [r for r in rows if r["stage"] == "record"]
    controls = ["worker", "stock"]
    if extended:
        controls += ["chunk4"]
        arms = controls + ["ordered", "dpp", "throughput"]
        (extra,) = [r for r in rows if r["stage"] == "extensions"]
        assert extra["calls"] == {
            f"{k}/{m}/{stage}": 40
            for k in ["ordered", "dpp"]
            for m in batches
            for stage in ["up", "down"]
        }
        assert extra["split"] == ({"8": 40} if 8 in batches else {})
        isa = json.loads((HERE / "isa_summary.json").read_bytes())
        assert opts["kernels"] == isa["kernels"]
        for kernel in isa["stats"]:
            assert kernel["otherwise_identical"] or (kernel["m"], kernel["stage"]) == (
                8,
                "up",
            )
    else:
        arms = controls + ["ordered", "throughput", "ordered2", "throughput2"]
    assert Counter(r["arm"] for r in records) == Counter(arms)
    for rec in records:
        assert rec["rows"] == batches and not rec["misses"]
        assert rec["attention"] == {str(m): 10 for m in batches}
        expect = {str(m): 40 for m in batches}
        if rec["arm"] in controls:
            assert (
                rec["independent"] == expect
                and not rec["trials"]
                and not rec["captured"]
            )
        else:
            assert rec["trials"] == expect and not rec["independent"]
            assert (
                rec["captured"]
                == rec["ready"]
                == [[m, 1024, 2048, 2112] for m in batches]
            )
    cases = defaultdict(list)
    for row in rows:
        if "case" in row:
            cases[row["case"]].append(row)
    assert len(cases) == rows[-1]["cases"]
    return opts, cases


def summarize(d, t, x, y, code, arm, b, n, steps, ref, current):
    assert ref["history"] == current["history"]
    assert (
        len(d["rows"]) == steps and d["rows"][0] == d["changed"][0] == d["top"][0] == 0
    )
    assert (ref["sha"] == current["sha"]) == (not any(d["changed"]))
    assert all(0 <= k <= m <= b for k, m in zip(d["top"], d["rows"], strict=True))
    assert all(
        w <= z <= w * VOCAB for w, z in zip(d["rows"], d["changed"], strict=True)
    )
    t.append(
        {
            "run": x,
            "suite": y,
            "batch": b,
            "prompt": n,
            "comparison": code,
            "policy": arm,
            "decode_rows": b * (steps - 1),
            "logits": b * (steps - 1) * VOCAB,
            "differing_rows": sum(d["rows"]),
            "differing_logits": sum(d["changed"]),
            "argmax_changes": sum(d["top"]),
            "first_position": d["first"],
            "max_absolute": d["max_abs"],
        }
    )


def primary(tag, dump):
    opts, cases = read(tag)
    args = opts["args"]
    bset = args["batches"]
    steps = args["steps"]
    assert set(cases) == {
        f"{b}/{n}" for b in bset for n in set(args["lengths"] + [16 // b])
    }
    expected = json.loads((HERE / (tag + "_tokens.json")).read_bytes())
    assert set(expected) == set(cases)
    cross = {}
    for case, records in cases.items():
        b, n = map(int, case.split("/"))
        key = f"ids_{b}_{n}"
        reference, *others = records
        assert (
            reference["history"]
            == sha256(json.dumps(expected[case]).encode()).hexdigest()
        )
        assert (
            reference["numel"] == b * steps * VOCAB
            and reference["dtype"] == "torch.bfloat16"
        )
        assert len(others) == 8
        initial = {"stock": reference}
        for row in others:
            arm = row["policy"]
            if row["repeat"] is None:
                assert arm not in initial and arm in ("ordered", "throughput")
                initial[arm] = row
                summarize(
                    row["vs_stock"],
                    dump,
                    tag,
                    "synthetic",
                    "vs_stock",
                    arm,
                    b,
                    n,
                    steps,
                    reference,
                    row,
                )
            else:
                if arm == "stock":
                    assert row["repeat"] == row["vs_stock"]
                code = "repeat" if row["arm"] == arm else "recapture"
                summarize(
                    row["repeat"],
                    dump,
                    tag,
                    "synthetic",
                    code,
                    arm,
                    b,
                    n,
                    steps,
                    initial[arm],
                    row,
                )
        cross[key] = initial
    return cross


def secondary(tag, dump, cross):
    opts, cases = read(tag, extended=True)
    matches = []
    seen = set()
    for case, records in cases.items():
        groups = {(r["arm"], r["i"]): r for r in records}
        assert len(records) == len(groups) == 11
        ref = groups["stock", 0]
        steps, b, n = ref["steps"], ref["batch"], ref["prompt"]
        suite = "text" if case.startswith("text_") else "synthetic"
        assert all(
            r["digest"] == ref["digest"]
            and r["history"] == ref["history"]
            and r["numel"] == b * steps * VOCAB
            and r["dtype"] == "torch.bfloat16"
            for r in records
        )
        for arm in ("ordered", "dpp", "throughput", "chunk4", "worker"):
            first, second = groups[arm, 0], groups[arm, 1]
            summarize(
                first["vs_stock"],
                dump,
                tag,
                suite,
                "recapture" if arm == "worker" else "vs_stock",
                "stock" if arm == "worker" else arm,
                b,
                n,
                steps,
                ref,
                first,
            )
            if arm in ("dpp", "chunk4"):
                summarize(
                    first["vs_ordered"],
                    dump,
                    tag,
                    suite,
                    "vs_ordered",
                    arm,
                    b,
                    n,
                    steps,
                    groups["ordered", 0],
                    first,
                )
            summarize(
                second["repeat"],
                dump,
                tag,
                suite,
                "repeat",
                "stock" if arm == "worker" else arm,
                b,
                n,
                steps,
                first,
                second,
            )
        if case in cross:
            seen.add(case)
            for arm in ("stock", "ordered", "throughput"):
                prior = cross[case][arm]
                cur = groups[arm, 0]
                assert prior["history"] == cur["history"]
                matches.append(
                    {
                        "case": case,
                        "arm": arm,
                        "elements": cur["numel"],
                        "same_bits": int(prior["sha"] == cur["sha"]),
                    }
                )
    if opts["args"]["all"]:
        assert seen == set(cross)
    return matches


def write(name, rows):
    target = HERE / name
    out = io.StringIO(newline="")
    w = csv.DictWriter(out, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
    if target.exists():
        assert target.read_bytes() == out.getvalue().encode()
    else:
        target.write_bytes(out.getvalue().encode())


def total(rows):
    result = defaultdict(Counter)
    for row in rows:
        batch = row["batch"]
        code = row["comparison"]
        group = "within" if code in ("repeat", "recapture") else code
        d = result[row["suite"], batch, group, row["policy"]]
        for col in (
            "decode_rows",
            "logits",
            "differing_rows",
            "differing_logits",
            "argmax_changes",
        ):
            d[col] += row[col]
    return [
        {"suite": k, "batch": b, "comparison": c, "policy": p, **d}
        for (k, b, c, p), d in sorted(result.items())
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("initial")
    parser.add_argument("extended", nargs="?")
    args = parser.parse_args()
    base = []
    first = primary(args.initial, base)
    write(args.initial + ".csv", base)
    write(args.initial + "_summary.csv", total(base))
    print(args.initial, len(base), "validated")
    if args.extended:
        latter = []
        matches = secondary(args.extended, latter, first)
        write(args.extended + ".csv", latter)
        write(args.extended + "_summary.csv", total(latter))
        if matches:
            write(args.extended + "_reverse.csv", matches)
        print(
            args.extended,
            len(latter),
            "validated",
            sum(x["same_bits"] for x in matches),
            "of",
            len(matches),
            "cross-process tensors identical",
        )
