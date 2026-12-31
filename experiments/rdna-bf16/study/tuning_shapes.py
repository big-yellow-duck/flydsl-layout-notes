"""Extend the stable lab indices with the BF16 DSpark projections."""

import csv, sys, io
from pathlib import Path

root = Path(__file__).resolve().parent


def build():
    rows = list(csv.DictReader((root / "sweep_shapes.csv").open()))
    assert [int(r["id"]) for r in rows] == list(range(161))
    for r in csv.DictReader((root / "targets.csv").open()):
        if r["tier"] != "2-draft":
            continue
        assert r["inkling"] and not r["fp8_geometry_only"]
        rows.append(
            dict(id=len(rows), n=r["n"], k=r["k"], kind="dense", source=r["inkling"])
        )
    assert len({(r["n"], r["k"]) for r in rows}) == len(rows) == 175
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


if __name__ == "__main__":
    path = root / "tuning_shapes.csv"
    text = build()
    if "--check" in sys.argv:
        assert path.read_text() == text
    else:
        path.write_text(text)
    print("175 unique BF16 geometries, 161 main and 14 draft-only")
