"""Reconcile the packaged gfx1151 selectors with the physical study ledger."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKER = HERE.parent / "worker"
RUNS = HERE / "lab1151/runs"
VETO = "gfx1151/6/6144/32/2048/2048/2048"


def check():
    manifest = WORKER / "SHA256SUMS"
    for line in manifest.read_text().splitlines():
        digest, name = line.split("  ", 1)
        assert hashlib.sha256((WORKER / name).read_bytes()).hexdigest() == digest, name
    tables = {
        p.stem: json.loads(p.read_bytes())
        for p in (WORKER / "lab1151/rdna_linear").glob("*routes.json")
    }
    shared = {}
    for name in ("shared", "shared_wmma", "shared_ordered", "shared_gate4"):
        rows = tables.pop(name + "_routes")
        if name in ("shared_ordered", "shared_gate4"):
            assert all(key.endswith("/2112") for key in rows)
        shared.update(rows)
    tables["shared"] = shared
    counts = Counter()
    reference = set()
    with (RUNS / "dec31/parity/physical_keys.csv").open() as stream:
        for row in csv.DictReader(stream):
            op, key = row["operation"], row["key"]
            assert (op, key) not in reference
            reference.add((op, key))
            mode = "eager" if "eager" in op else "graph"
            assert row["mode"] == mode and row["paired"] == "1"
            selected = key in tables[op]
            expected = row["registered"] == "1" and key != VETO
            assert selected == expected, (op, key)
            counts[mode] += selected
            counts["retired"] += not selected and row["shipped"] == "1"
    assert len(reference) == 8736
    assert counts == {"graph": 2652, "eager": 1614, "retired": 17}
    for family in ("gdn", "qsa"):
        expected = {}
        for layout in ("compact_hold", "padded_final"):
            path = RUNS / "dec31_pairs" / layout / f"{family}_pair_routes.json"
            expected.update(json.loads(path.read_bytes()))
        if family == "gdn":
            del expected[VETO]
        assert expected == tables[family + "_pair_routes"]
    totals = Counter()
    for op, table in tables.items():
        totals["eager" if "eager" in op else "graph"] += len(table)
    assert totals == {"graph": 3364, "eager": 1698}
    print("Reference:", dict(counts), "Packaged:", dict(totals))


if __name__ == "__main__":
    check()
