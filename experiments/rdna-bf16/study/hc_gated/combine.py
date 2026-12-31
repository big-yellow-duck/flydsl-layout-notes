"""Rebuild both HC tables from disjoint independently confirmed shape groups.

Each group contains two per-mode confirmation logs. Corresponding rotation
logs are required for each pitch-272 nominee that passed both confirmations.
The prior in every raw row must match the supplied single-projection table.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from .plans import ARCHES, GRAPHS, PREFILLS, route_key
from .review import publish


def atomic(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def stage(dst, arch, mode, sources, controls):
    eager = mode == "eager"
    names = {}
    for phase in ("confirm", "rotate"):
        pair = []
        for i in range(2):
            name = f"{mode}_{phase}{i}.jsonl"
            lines = []
            for src in sources:
                path = src / name
                if phase == "rotate" and not path.exists():
                    continue
                lines.extend(path.read_bytes().splitlines())
            if not lines:
                continue
            result = dst / name
            result.write_bytes(b"\n".join(lines) + b"\n")
            pair.append(result)
        assert len(pair) == 2 or (not pair and phase == "rotate")
        names[phase] = pair
    suffix = "eager_routes.json" if eager else "routes.json"
    params = SimpleNamespace(
        **names,
        csv=dst / (mode + ".csv"),
        routes=controls / suffix,
        out=dst / ("hc_" + suffix),
        eager=eager,
        verify=False,
    )
    rows, winners = publish(params)
    widths = (*GRAPHS, *PREFILLS) if eager else GRAPHS
    expected = {route_key(arch, m, p) for m in widths for p in (256, 272)}
    assert {r["key"] for r in rows} == expected and len(rows) == len(expected)
    params.verify = True
    publish(params, verbose=False)
    return winners


def combine(arch, logs, tables, graph, eager, controls):
    assert graph and (eager or arch == "gfx1151")
    if not eager:
        # An empty table leaves the default HC implementation in place.
        installed = tables / "hc_eager_routes.json"
        if installed.exists() and installed.read_text().strip() != "{}":
            raise ValueError("The graph run cannot overwrite active eager routes")
        if any(logs.glob("eager_*.jsonl")):
            raise ValueError("Graph-only run would leave stale eager evidence")
    for src in graph + eager:
        assert src.resolve() != logs.resolve()
    with TemporaryDirectory() as d:
        root = Path(d)
        results = {
            mode: stage(root, arch, mode, src, controls)
            for mode, src in (("graph", graph), ("eager", eager))
            if src
        }
        if not eager:
            (root / "hc_eager_routes.json").write_text("{}\n")
        logs.mkdir(exist_ok=True, parents=True)
        tables.mkdir(exist_ok=True, parents=True)
        for name in ("routes.json", "eager_routes.json"):
            if controls.resolve() != tables.resolve():
                raw = (controls / name).read_bytes()
                if (tables / name).exists() and raw != (tables / name).read_bytes():
                    raise ValueError(
                        f"Control {name} is different in the output folder"
                    )
                atomic(tables / name, raw)
        for p in root.iterdir():
            atomic((tables if p.suffix == ".json" else logs) / p.name, p.read_bytes())
        for old in logs.glob("*_rotate?.jsonl"):
            if not (root / old.name).exists():
                raise ValueError(f"Stale rotation in destination: {old}")
        return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("arch", choices=ARCHES)
    for field in ("logs", "tables", "controls"):
        ap.add_argument("--" + field, type=Path, required=True)
    ap.add_argument("--graph", type=Path, nargs="+", required=True)
    ap.add_argument("--eager", type=Path, nargs="+", default=[])
    combine(**vars(ap.parse_args()))
