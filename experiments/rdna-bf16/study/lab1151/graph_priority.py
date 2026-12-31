"""Re-run the exact initial nominees on device events without re-screening.

Preserve the original comparisons and their pre-existing non-captured paths.
New and old confirmations must use the same plan and different seeds.
"""

import argparse, json
from plans import root, runs, rows
from review import data, publish

UPDATES = {
    "qgraphs": ("qe_device", "vllm", 553991),
    "qfunc": ("qf_device", "torch", 662719),
    "gvx": ("gvx_device", "vllm", 713901),
    "gwide": ("gwide_device", "vllm", 781394),
}


def verify():
    base = json.loads((root / "priority_extra.json").read_bytes())
    for g in base["groups"]:
        if g.get("mode", "graph") != "graph":
            continue
        name = g["plan"]
        tag, caller, _ = UPDATES[name]
        assert caller == g.get("caller", "vllm")
        initial = {data(r)["seed"] for r in g["runs"]}
        g["runs"] = [tag + "_a", tag + "_b"]
        for run in g["runs"]:
            assert data(run)["seed"] not in initial
            assert data(run)["clock"] == "hip_event_per_replay"
    path = root / "priority_events.json"
    path.write_text(json.dumps(base, indent=2) + "\n")
    report = publish(path, runs / "priority_device", False)
    assert sum(r["mode"] == "graph" for r in report) == 613
    for row in report:
        if row["mode"] == "graph":
            assert row["clock"] == "hip_event_per_replay"
    # Re-running the same graph and rotation cannot rescue a prior veto.
    assert all(r["passed"] for r in rows(["qstack"]))
    for name in ["eager_routes.json", "functional_eager_routes.json"]:
        assert (runs / "priority_device" / name).read_bytes() == (
            runs / "priority_extra" / name
        ).read_bytes()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["primary", "wide", "verify"])
    args = p.parse_args()
    if args.action == "verify":
        verify()
    else:
        for plan, (tag, caller, seed) in UPDATES.items():
            if plan.startswith("q") == (args.action == "primary"):
                print(tag, plan, caller, seed)
