"""Summarize teacher-forced text trials without storing content or token IDs."""

import argparse
import json
from pathlib import Path

from report import write

HERE = Path(__file__).resolve().parent
LAB1201 = HERE.parents[1] / "lab1201/runs"


def summarize(tag):
    rows = [
        r
        for r in map(json.loads, (HERE / (tag + ".jsonl")).read_text().splitlines())
        if r["stage"] == "result" and r["case"].startswith("text_")
    ]
    assert {r["batch"] for r in rows} == {1, 2, 4, 8}
    for b in (1, 2, 4, 8):
        records = [r for r in rows if r["batch"] == b]
        assert len(records) == 11
        (ref,) = [r for r in records if r["arm"] == "stock"]
        assert ref["steps"] == 32 and ref["prompt"] == 64
        assert all(r["digest"] == ref["digest"] for r in records)
        for campaign in ("g2_anchor", "g2_auto", "g2_throughput", "g2_behavior"):
            assert (
                ref["digest"].encode() in (LAB1201 / (campaign + ".jsonl")).read_bytes()
            )
        by = {(r["arm"], r["i"]): r for r in records}
        for arm in ("worker", "ordered", "dpp", "throughput", "chunk4"):
            first = by[arm, 0]
            duplicate = by[arm, 1]
            assert len(first["hits"]) == 32 and all(
                len(row) == b for row in first["hits"]
            )
            before = [x for row in ref["hits"][1:] for x in row]
            after = [x for row in first["hits"][1:] for x in row]
            differences = first["vs_stock"]
            assert all(differences[k][0] == 0 for k in ("changed", "rows", "top"))
            assert (first["sha"] == duplicate["sha"]) == (
                sum(duplicate["repeat"]["changed"]) == 0
            )
            yield {
                "batch": b,
                "arm": arm if arm != "worker" else "independent-copy",
                "decode_rows": 31 * b,
                "stock_ref_hits": sum(before),
                "ref_hits": sum(after),
                "flips_into_ref": sum(
                    b and not a for a, b in zip(before, after, strict=True)
                ),
                "flips_out_of_ref": sum(
                    a and not b for a, b in zip(before, after, strict=True)
                ),
                "argmax_changes": sum(differences["top"]),
                "including_tied": sum(differences["ties"]),
                "stock_above_90": sum(differences["high_reference"][1:]),
                "changes_above_90": sum(differences["high"]),
                "repeat_differing_rows": sum(duplicate["repeat"]["rows"]),
                "prompt_target_digest": first["digest"],
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    args = parser.parse_args()
    data = list(summarize(args.tag))
    write(args.tag + "_text.csv", data)
    for k in ("independent-copy", "ordered", "dpp", "throughput", "chunk4"):
        grp = [r for r in data if r["batch"] <= 4 and r["arm"] == k]
        print(
            k,
            {
                m: sum(r[m] for r in grp)
                for m in (
                    "decode_rows",
                    "ref_hits",
                    "argmax_changes",
                    "including_tied",
                    "stock_above_90",
                    "changes_above_90",
                )
            },
        )
