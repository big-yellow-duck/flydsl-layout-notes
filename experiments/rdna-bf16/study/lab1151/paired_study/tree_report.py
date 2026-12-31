"""Compress the cancellation probes into per-shape rotation rules."""

import json
from collections import Counter

from review import F, csv_out, save


def signature(r):
    assert r["k"] == 2048 and r["stride"] == 2112
    assert r["mixed_cols"] == 0 and "-1" not in r["hist"]
    if r["mixed_rows"]:
        axis = "row"
        assert not r["rotated"]
        anchors = r["tile_starts"]
        assert len(anchors) == (r["m"] + 15) // 16
        assert all(len(v) == r["n"] // 16 and len(set(v)) == 1 for v in anchors)
        values = [v[0] for v in anchors]
    else:
        axis = "column"
        assert r["rotated"] == [0, 0]
        values = (r["starts"] * (r["n"] // 16))[: r["n"] // 16]
    span = next(i for i, value in enumerate(values) if value)
    assert all(value == (i // span * 8) % 128 for i, value in enumerate(values))
    return axis, 16 * span


def summarize():
    records = [
        r
        for name in ("stock_tree", "upper_tree")
        for r in map(json.loads, (F / f"{name}.jsonl").read_text().splitlines())
    ]
    assert len(records) == len({(r["sid"], r["m"]) for r in records}) == 99
    rows = []
    for r in sorted(records, key=lambda r: (r["sid"], r["m"])):
        axis, span = signature(r)
        rows.append(
            {
                "sid": r["sid"],
                "m": r["m"],
                "n": r["n"],
                "axis": axis,
                "span": span,
                "step_k16": 8,
                "period_k16": 128,
                "observed_elements": 2 * r["m"] * r["n"],
                "linear_start_mismatch": sum(r["raw"]),
                "corrected_mismatch": sum(r["rotated"]) if r["rotated"] else None,
            }
        )
    csv_out(F / "order_signatures.csv", rows)
    totals = {}
    for axis in ("column", "row"):
        group = [r for r in rows if r["axis"] == axis]
        totals[axis] = {
            "shapes": len(group),
            "spans": dict(Counter(r["span"] for r in group)),
            "linear_start_mismatch": sum(r["linear_start_mismatch"] for r in group),
            "observed_elements": sum(r["observed_elements"] for r in group),
            "corrected_mismatch": sum(r["corrected_mismatch"] for r in group)
            if axis == "column"
            else None,
        }
    print(totals)
    save(F / "order_summary.json", totals)


if __name__ == "__main__":
    summarize()
