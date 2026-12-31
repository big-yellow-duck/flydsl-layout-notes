"""Pair each history across attention backends, then compare only repeated runs within one backend."""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from report import primary, write

HERE = Path(__file__).resolve().parent


def read(tag):
    r = list(map(json.loads, (HERE / (tag + ".jsonl")).read_text().splitlines()))
    assert r[-1] == {"stage": "complete", "cases": 15}
    options = r[0]
    assert options["stage"] == "options" and options["args"]["tag"] == tag
    cases = defaultdict(list)
    for x in r:
        if "case" in x:
            cases[x["case"]].append(x)
    assert len(cases) == 15
    return (
        options,
        {
            k: [x for x in r if x["stage"] == k]
            for k in ["record", "ready", "signs", "capture_plan"]
        },
        cases,
    )


def validate(bf16, octave):
    primary(bf16, [])
    base, a, cases = read(bf16)
    opts, b, replays = read(octave)
    assert opts["args"] == {**base["args"], "tag": octave, "history": bf16}
    for k in ("torch", "vllm", "model", "plan"):
        assert opts[k] == base[k]
    raw = (HERE / "private/octave.py").read_bytes()
    assert sha256(raw).hexdigest() == opts["source"]
    assert (HERE / (octave + "_tokens.json")).read_bytes() == (
        HERE / (bf16 + "_tokens.json")
    ).read_bytes()
    assert b["record"] == a["record"] and b["capture_plan"] == a["capture_plan"]
    assert (
        len(b["ready"]) == 1
        and b["ready"][0]["qsa"] == "torch.ops._C.octave_decode_sparse"
    )
    assert b["ready"][0]["cache"] == "octave_k3v3_compact"
    assert b["ready"][0]["mode"] == a["ready"][0]["mode"] == "FULL_AND_PIECEWISE"
    assert not a["signs"]
    first, second = b["signs"]
    assert (
        first["when"] == "before"
        and first["tables"] > 0
        and dict(first, when="after") == second
    )
    assert cases.keys() == replays.keys()
    out = []
    for key in cases:
        batch, n = map(int, key.split("/"))
        refs = {}
        for x, y in zip(cases[key], replays[key], strict=True):
            for k in (
                "stage",
                "case",
                "arm",
                "policy",
                "history",
                "n",
                "numel",
                "dtype",
            ):
                assert x.get(k) == y.get(k)
        for backend, rows in [
            ("bf16", cases[key]),
            ("octave_k3v3_compact", replays[key]),
        ]:
            anchor, *trials = rows
            assert len(trials) == 8 and anchor["dtype"] == "torch.bfloat16"
            refs = {"stock": anchor}
            assert all(t["history"] == anchor["history"] for t in trials)
            for row in trials:
                arm = row["policy"]
                if arm not in refs:
                    assert row["repeat"] is None
                    refs[arm] = row
                    continue
                repeat = row["repeat"]
                assert (row["sha"] == refs[arm]["sha"]) == (not any(repeat["changed"]))
                assert all(len(repeat[k]) == 34 for k in ("rows", "top", "changed"))
                assert all(
                    0 <= t <= r <= batch
                    for t, r in zip(repeat["top"], repeat["rows"], strict=True)
                )
                assert all(
                    r <= c <= r * 248320
                    for r, c in zip(repeat["rows"], repeat["changed"], strict=True)
                )
                assert repeat["first"] == next(
                    (n - 1 + i for i, r in enumerate(repeat["rows"]) if r), None
                )
                for step in range(34):
                    out.append(
                        {
                            "backend": backend,
                            "batch": batch,
                            "prompt": n,
                            "policy": arm,
                            "history": row["history"],
                            "graph": "same"
                            if arm == row["arm"]
                            else "independent_copy",
                            "phase": "decode" if step else "prefill",
                            "step": step,
                            "position": n - 1 + step,
                            "comparisons": batch,
                            "different_rows": repeat["rows"][step],
                            "argmax_changes": repeat["top"][step],
                            "different_logits": repeat["changed"][step],
                        }
                    )
    return out


def reduce(rows):
    summary = defaultdict(Counter)
    for rec in rows:
        k = (rec["backend"], rec["policy"], rec["phase"], rec["graph"])
        for label in (
            "comparisons",
            "different_rows",
            "argmax_changes",
            "different_logits",
        ):
            summary[k][label] += rec[label]
        stage = "through_31" if rec["position"] < 32 else "from_32"
        for label in ("comparisons", "different_rows", "argmax_changes"):
            summary[k][stage + "_" + label] += rec[label]
        if rec["different_rows"]:
            summary[k]["first_row"] = min(
                rec["position"], summary[k].get("first_row", 10**6)
            )
        if rec["argmax_changes"]:
            summary[k]["first_flip"] = min(
                rec["position"], summary[k].get("first_flip", 10**6)
            )
    return [
        {
            "backend": backend,
            "policy": arm,
            "phase": phase,
            "graph": graph,
            "first_row": q.get("first_row"),
            "first_flip": q.get("first_flip"),
            **q,
        }
        for (backend, arm, phase, graph), q in sorted(summary.items())
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bf16")
    parser.add_argument("octave")
    args = parser.parse_args()
    details = validate(args.bf16, args.octave)
    summary = reduce(details)
    # Short prefixes keep the common prefill before the dense two-wave boundary.
    short = [d for d in details if d["prompt"] <= 32]
    assert len(short) == 9 * 2 * 3 * 2 * 34
    write(args.octave + "_short_prefix_summary.csv", reduce(short))
    write(args.octave + "_paired.csv", details)
    write(args.octave + "_paired_summary.csv", summary)
    for backend in ("bf16", "octave_k3v3_compact"):
        for phase in ("prefill", "decode"):
            for p in ("stock", "ordered", "throughput"):
                current = [
                    q
                    for q in summary
                    if (q["backend"], q["phase"], q["policy"]) == (backend, phase, p)
                ]
                assert len(current) == 2
                print(
                    backend,
                    phase,
                    p,
                    *[
                        sum(q[n] for q in current)
                        for n in (
                            "comparisons",
                            "different_rows",
                            "argmax_changes",
                            "through_31_comparisons",
                            "through_31_different_rows",
                        )
                    ],
                    min(
                        (q["first_row"] for q in current if q["first_row"] is not None),
                        default=None,
                    ),
                )
