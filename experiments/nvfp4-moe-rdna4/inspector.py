"""Refresh the standalone selector explorer from the checked grid and preset table."""

import argparse
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "selector.html"
MARKER = '<script type="application/json" id="records">'
METRICS = [
    "p10_us",
    "p50_us",
    "p90_us",
    "target85_us",
    "target95_us",
    "tuned_us",
    "specialist_us",
    "saved_pct",
    "roof_pct",
    "scaled_roof_pct",
    "stream_us",
    "compute_us",
    "gate_fill_pct",
    "down_fill_pct",
]
COUNTS = [
    "specialist",
    "active",
    "max_routes",
    "rounds",
    "paired_wins",
    "rounds_at_85",
    "rounds_at_95",
]


def load(directory):
    presets = json.loads((directory / "presets.json").read_text())
    records = []
    with (directory / "grid.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            label = row["label"]
            model, m = row["model"], int(row["m"])
            assert label == f"{model}-m{m}"
            plan = presets.pop(label)
            dims = plan["shape"]
            assert dims["tokens"] == m and plan["scratch_bytes"] == int(
                row["scratch_bytes"]
            )
            for field in ("experts", "hidden", "intermediate", "top_k"):
                assert dims[field] == int(row[field])
            assert plan["gate_up"]["method"] == row["gate"]
            assert plan["down"]["method"] == row["down"]
            if "dispatch" in plan:
                trace = plan["dispatch"]
                assert trace["kernel_launches"] == int(row["kernel_launches"])
                assert trace["memsets"] == int(row["memsets"])
                assert trace["order"] == row["launch_order"].split()
                assert (
                    len(trace["order"]) == trace["kernel_launches"] + trace["memsets"]
                )
            data = {k: float(row[k]) for k in METRICS}
            counts = {k: int(row[k]) for k in COUNTS}
            assert all(math.isfinite(x) for x in data.values())
            assert 0 < data["p10_us"] <= data["p50_us"] <= data["p90_us"]
            ideal = max(data["stream_us"], data["compute_us"])
            assert math.isclose(
                data["roof_pct"], 100 * ideal / data["p50_us"], abs_tol=1e-5
            )
            for target in (85, 95):
                assert math.isclose(
                    data[f"target{target}_us"], ideal * 100 / target, abs_tol=1e-5
                )
            assert row["decision"] in {"selector", "specialist", "reused"}
            records.append(
                dict(
                    model=model,
                    label=label,
                    plan=plan,
                    decision=row["decision"],
                    **counts,
                    **data,
                )
            )
    models = list(dict.fromkeys(r["model"] for r in records))
    assert not presets and len(models) == 5 and len(records) == 70
    for model in models:
        sizes = [r["plan"]["shape"]["tokens"] for r in records if r["model"] == model]
        assert sorted(sizes) == [1 << j for j in range(14)]
    return records


def render(records):
    base = TEMPLATE.read_text()
    assert base.count(MARKER) == 1
    start = base.index(MARKER) + len(MARKER)
    stop = base.index("</script>", start)
    rows = (json.dumps(r, separators=(",", ":"), allow_nan=False) for r in records)
    data = ",\n".join(rows).replace("<", r"\u003c")
    return base[:start] + "\n[\n" + data + "\n]\n" + base[stop:]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE, help="Report directory")
    root = parser.parse_args().out
    (root / TEMPLATE.name).write_text(render(load(root)))
