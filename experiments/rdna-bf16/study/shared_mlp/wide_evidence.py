"""Rebuild the large-M shared projection table and validate both activations."""

from argparse import ArgumentParser
from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path

from hc_gated.review import save
from .evidence import ROOT, ARCHES, trace
from .review import records
from .wide_search import confirm as wide_confirm
from .ordered_search import confirm as ordered_confirm

MODES = ("hip", "compiled")


def folder_name(family):
    if family not in ("wmma", "ordered"):
        raise ValueError("Invalid backend")
    return "shared_" + family


def qualify(root, arch, controls, family="wmma"):
    confirm = ordered_confirm if family == "ordered" else wide_confirm
    lab = root / ("lab" + arch[3:])
    base = lab / "runs" / folder_name(family)
    routes = {}
    data = {mode: [] for mode in MODES}
    for tp in (1, 2):
        folder = base / f"tp{tp}"
        active = {}
        for mode in MODES:
            with redirect_stdout(io.StringIO()):
                active[mode] = confirm(folder, tp, mode, controls)
            for label in ("rotate", "single"):
                for i in (0, 1):
                    path = folder / mode / f"{label}{i}.jsonl"
                    for r in records(path):
                        assert r["rounds"] >= 24
                        assert r["key"].split("/")[0] == arch
                        if arch in ("gfx1151", "gfx1201"):
                            assert r["weights"] == bool(i)
                        assert r["actual"] == bool(arch == "gfx1151" and tp == 1 and i)
        kept = {
            k: v for k, v in active["hip"].items() if active["compiled"].get(k) == v
        }
        assert kept == json.loads((folder / "routes.json").read_bytes())
        assert not routes.keys() & kept.keys()
        routes.update(kept)
        for mode in MODES:
            path = folder / mode / "results.csv"
            with path.open() as f:
                for row in csv.DictReader(f):
                    row["kernel_family"] = family
                    row["mode_passed"] = row["key"] in active[mode]
                    row["status"] = "selected" if row["key"] in kept else "independent"
                    row["path"] = str(path.relative_to(root))
                    data[mode].append(row)
    assert {r["key"] for r in data["compiled"]} == {r["key"] for r in data["hip"]}
    return routes, data


def validate_isa(base, routes, data):
    table = {}
    for record in records(base / "final.isa.jsonl"):
        k = record["key"], record["stage"], record["fp32_silu"]
        assert k not in table and record["digest"] and record["wavefront_size"] == 32
        kind = "dot" if "sigmoid" in record["spec"] else "wmma"
        assert record[kind] > 0 and record["group_segment_fixed_size"] <= 65536
        assert not any(
            record[v]
            for v in (
                "vgpr_spill_count",
                "sgpr_spill_count",
                "private_segment_fixed_size",
                "scratch",
            )
        )
        table[k] = record
    expected = set()
    for mode, rows in data.items():
        for row in rows:
            key = row["key"]
            if key not in routes:
                continue
            for stage, cfg in routes[key].items():
                if not cfg:
                    continue
                k = key, stage, mode == "compiled" and stage == "up"
                assert table[k]["spec"] == cfg
                row[stage + "_isa"] = table[k]["digest"]
                expected.add(k)
    assert set(table) == expected


def inspect(root, arch, strict=True, family="wmma"):
    lab = root / ("lab" + arch[3:])
    tables = lab / "rdna_linear"
    base = lab / "runs" / folder_name(family)
    path = tables / (folder_name(family) + "_routes.json")
    if not strict and not path.exists():
        return {mode: [] for mode in MODES}
    routes, data = qualify(root, arch, tables / "routes.json", family)
    assert json.loads(path.read_bytes()) == routes
    if strict and routes:
        validate_isa(base, routes, data)
        for mode, rows in data.items():
            folder = base / ("profile_" + mode)
            assert sum(
                p.read_text().count("Activation mode " + mode)
                for p in folder.glob("*.log")
            ) == len(routes)
            trace(root, arch, routes, rows, folder)
            if family == "ordered":
                assert all(
                    row["worker_max_l2"] == 0 for row in rows if row["key"] in routes
                )
    return data


def load(root=ROOT, strict=True, arches=ARCHES, family="wmma"):
    merged = {mode: [] for mode in MODES}
    for arch in arches:
        for mode, rows in inspect(root, arch, strict, family).items():
            merged[mode].extend(rows)
    return merged


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("arch", choices=ARCHES)
    p.add_argument("--family", choices=("wmma", "ordered"), default="wmma")
    p.add_argument(
        "--publish",
        type=Path,
        help="Directory containing the live independent controls and destination table",
    )
    a = p.parse_args()
    if a.publish:
        table, rows = qualify(ROOT, a.arch, a.publish / "routes.json", a.family)
        save(a.publish / (folder_name(a.family) + "_routes.json"), table)
    else:
        rows = inspect(ROOT, a.arch, family=a.family)
    for mode, group in rows.items():
        print(
            a.arch,
            mode,
            sum(v["status"] == "selected" for v in group),
            "of",
            len(group),
            "retained",
        )
