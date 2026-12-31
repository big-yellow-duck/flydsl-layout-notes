"""Reconcile complete HC graph trials with a changed independent projection table.

Use 'changes' to find affected projections before scheduling new work.
'combine' uses the last supplied study for each key, regardless of outcome.
Every original study and the combined publication must pass the ordinary HC
review. Retain all raw samples and consult the per-key provenance on recheck.
"""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from hc_gated.plans import GRAPHS, parse, route_key
from hc_gated.review import publish, save

LAB = Path(__file__).resolve().parent
BASE = LAB / "runs/dec31_hc"
ARCH = "gfx1151"
ALL = {route_key(ARCH, m, p) for m in GRAPHS for p in (256, 272)}


def read(path):
    return json.loads(path.read_bytes())


def digest(paths):
    result = hashlib.sha256()
    for path in paths:
        result.update(path.read_bytes())
    return result.hexdigest()


def directory(label):
    assert label.replace("_", "").isalnum()
    return BASE / label


def run_keys(root):
    return {k: (root, spec) for k, spec in read(root / "graph_plan.json").items()}


def controls(key, selectors):
    _, m, _ = parse(key)
    return None if m in (1, 2, 4) else selectors.get(route_key(ARCH, m, 256))


def audit(root):
    timer = digest(LAB / x for x in ("event_trial.py", "graph_events.py"))
    files = {}
    for phase, fname in (
        ("confirm", "graph_plan.json"),
        ("rotate", "graph_rotplan.json"),
    ):
        plan = read(root / fname)
        types = {v["kernel"] for v in plan.values()}
        assert types <= {"dot", "wmma", "split", "subwave"}
        modules = ["bench", "dot", "wmma"] + [
            x for x in ("split", "subwave") if x in types
        ]
        sources = digest(
            [
                root / fname,
                root / "routes.json",
                *(LAB.parent / "hc_gated" / (m + ".py") for m in modules),
            ]
        )
        for i in range(2):
            path = root / f"graph_{phase}{i}.jsonl"
            if not plan:
                assert phase == "rotate" and not path.exists()
                continue
            lines = path.read_bytes().splitlines()
            raw = {json.loads(line)["key"]: line for line in lines}
            assert len(lines) == len(raw) and raw.keys() == plan.keys()
            assert list(raw) == sorted(plan, key=parse, reverse=bool(i))
            for key, line in raw.items():
                row = json.loads(line)
                assert row["source_sha"] == sources and row["timer_sha"] == timer
                assert row["clock"] == "hip_event_per_replay"
                assert row["actual"] == row["reverse"] == bool(i)
                assert row["rotate"] == (phase == "rotate")
                assert row["weights"] == (row["rotate"] or row["actual"])
                assert row["aa"] and row["specs"] == [plan[key]]
            files[path.name] = raw
    approve(root, verify=True)
    return files


def approve(root, *, verify):
    return publish(
        SimpleNamespace(
            confirm=[root / f"graph_confirm{i}.jsonl" for i in range(2)],
            rotate=sorted(root.glob("graph_rotate?.jsonl")),
            csv=root / "graph.csv",
            routes=root / "routes.json",
            out=root / "hc_routes.json",
            eager=False,
            verify=verify,
        ),
        verbose=False,
    )


def compose(out, paths, routes, *, verify):
    assert paths and out not in paths
    data = {}
    choices = {}
    for path in paths:
        data[path] = audit(path)
        choices.update(run_keys(path))
    assert set(choices) == ALL
    selectors = read(routes)
    origins = {path: read(path / "routes.json") for path in paths}
    for key, (owner, _) in choices.items():
        if controls(key, origins[owner]) != controls(key, selectors):
            raise ValueError(f"Missing fresh control for {key}")
    if not verify:
        out.mkdir(exist_ok=False)
    payload = {
        "routes.json": routes.read_bytes(),
        "origins.json": (
            json.dumps(
                {key: path.name for key, (path, _) in choices.items()},
                sort_keys=True,
                indent=2,
            )
            + "\n"
        ).encode(),
    }
    for phase in ("confirm", "rotate"):
        for i in range(2):
            name = f"graph_{phase}{i}.jsonl"
            lines = [
                data[owner][name][key]
                for key in sorted(choices, key=parse, reverse=bool(i))
                for owner, _ in [choices[key]]
                if key in data[owner].get(name, {})
            ]
            if lines:
                payload[name] = b"\n".join(lines) + b"\n"
            else:
                assert phase == "rotate" and not (out / name).exists()
    for fname, contents in payload.items():
        if verify:
            assert (out / fname).read_bytes() == contents
        else:
            (out / fname).write_bytes(contents)
    rows, winners = approve(out, verify=verify)
    if verify:
        print("Reconstructed", len(winners), "of", len(rows), "graph choices")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("changes", "audit", "combine", "verify"))
    ap.add_argument("studies", nargs="+", type=directory)
    ap.add_argument("--routes", type=Path, default=BASE / "initial/routes.json")
    ap.add_argument("--label", type=directory, default=BASE / "final")
    args = ap.parse_args()
    if args.mode == "changes":
        new = read(args.routes)
        changes = {}
        for path in args.studies:
            old = read(path / "routes.json")
            for key, (_, spec) in run_keys(path).items():
                if controls(key, old) != controls(key, new):
                    changes[key] = spec
                else:
                    changes.pop(key, None)
        save(args.label.with_suffix(".changes.json"), changes)
        print(len(changes), "changed keys", sorted(changes, key=parse))
    elif args.mode == "audit":
        for path in args.studies:
            audit(path)
            print(path.name, "verified")
    else:
        if args.mode == "combine":
            compose(args.label, args.studies, args.routes, verify=False)
        compose(args.label, args.studies, args.routes, verify=True)
