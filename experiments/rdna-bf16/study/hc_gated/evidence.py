"""Reproduce the installed HC choices and match them to the registered worker traces."""

import argparse
import csv
from pathlib import Path
from types import SimpleNamespace
from .plans import ARCHES, GRAPHS, PREFILLS, route_key
from .review import publish
from .counters import verify

ROOT = Path(__file__).resolve().parents[1]


def check_mode(root, arch, mode, strict=True):
    lab = root / ("lab" + arch[3:])
    logs = lab / "runs" / "hc"
    eager = mode == "eager"
    tables = lab / "rdna_linear"
    suffix = "eager_routes.json" if eager else "routes.json"
    args = SimpleNamespace(
        confirm=[logs / f"{mode}_confirm{i}.jsonl" for i in range(2)],
        rotate=sorted(logs.glob(f"{mode}_rotate?.jsonl")),
        csv=logs / (mode + ".csv"),
        routes=tables / suffix,
        out=tables / ("hc_" + suffix),
        eager=eager,
        verify=True,
    )
    rows, table = publish(args, verbose=False)
    sizes = (*GRAPHS, *PREFILLS) if eager else GRAPHS
    keys = {route_key(arch, m, pitch) for m in sizes for pitch in (256, 272)}
    if not strict and not any(r["m"] in (48, 56) for r in rows):
        keys -= {route_key(arch, m, pitch) for m in (48, 56) for pitch in (256, 272)}
    assert len(rows) == len(keys) and {r["key"] for r in rows} == keys
    for r in rows:
        r["evidence"] = "|".join(
            str((logs / p).relative_to(root)) for p in r["evidence"].split("|")
        )
        if r["layers"]:
            r["rotation_evidence"] = "|".join(
                str((logs / p).relative_to(root))
                for p in r["rotation_evidence"].split("|")
            )
    return rows, table


def load(root=ROOT, strict=True, arches=ARCHES):
    rows = []
    for arch in arches:
        lab = root / ("lab" + arch[3:])
        folder = lab / "runs" / "hc" / "profile"
        modes, group = {}, []
        for mode, name in (
            ("graph", "hc_routes.json"),
            ("eager", "hc_eager_routes.json"),
        ):
            if not strict and not (lab / "rdna_linear" / name).exists():
                continue
            if (
                mode == "eager"
                and arch == "gfx1151"
                and (lab / "rdna_linear" / name).read_text().strip() == "{}"
            ):
                assert not any(folder.parent.glob("eager_*.jsonl"))
                continue
            results, table = check_mode(root, arch, mode, strict)
            modes[mode] = table
            group.extend(results)
        if not group:
            continue
        if any(modes.values()) and (strict or folder.is_dir()):
            samples = list(verify(folder, arch, modes))
            stats = {(r["mode"], r["key"], r["method"]): r for r in samples}
            assert len(samples) == len(stats)
            for r in group:
                if r["decision"] != "fused":
                    continue
                for method in ("stock", "independent", "worker"):
                    sample = stats[r["mode"], r["key"], method]
                    assert sample["SQ_WAVES_sum"] > 0 and sample["replays"] == 5
                    r[method + "_dispatches"] = sample["dispatches"]
                    r[method + "_waves"] = sample["SQ_WAVES_sum"]
                r["worker_scratch"] = sample["Scratch_Size"]
                r["trace"] = str(folder.relative_to(root))
        rows.extend(group)
    return rows


def write(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", choices=ARCHES, action="append")
    p.add_argument("--preview", action="store_true")
    args = p.parse_args()
    data = load(strict=not args.preview, arches=args.arch or ARCHES)
    if not args.preview and not args.arch:
        write(ROOT / "hc_gated" / "results.csv", data)
    for a in args.arch or ARCHES:
        for mode in ("graph", "eager"):
            part = [r for r in data if (r["arch"], r["mode"]) == (a, mode)]
            if not part:
                continue
            print(
                a,
                mode,
                sum(r["decision"] == "fused" for r in part),
                "of",
                len(part),
                "profiled",
                sum("trace" in r for r in part),
            )
