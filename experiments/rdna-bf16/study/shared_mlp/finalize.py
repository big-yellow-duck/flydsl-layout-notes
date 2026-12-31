"""Recompute discovery, freeze both TP widths, and snapshot independent controls."""

from argparse import ArgumentParser
from contextlib import redirect_stdout
import io
import json
from pathlib import Path

from hc_gated.review import save
from . import ordered_search as ordered, wide_search as wide
from .wide_evidence import ROOT, ARCHES, folder_name


def read(path):
    return json.loads(path.read_bytes())


def verify(folder, plan_path, tp, backend):
    plan = read(plan_path)
    pair = lambda name: [folder / f"{name}{i}.jsonl" for i in (0, 1)]
    with redirect_stdout(io.StringIO()):
        if backend == "ordered":
            joint = ordered.shortlist(plan, pair("screen"), tp, 3)
            hold = ordered.select(joint, pair("rotate"), pair("single"))
        else:
            joint = wide.nominate(plan, pair("screen"), tp, 2)
            hold = wide.freeze(joint, pair("rotate"), pair("single"))
    assert joint == read(folder / "joint.json")
    assert hold == read(folder / "hold.json")
    return hold


def freeze(root, arch, backend, base, check=False):
    inputs = root / "lab1151/runs/wide" / arch
    trials = ("ordered_grid",) if backend == "ordered" else ("screen", "transfer")
    jobs = {}
    for tp in (1, 2):
        folder = base / f"tp{tp}"
        combined = {}
        for trial in trials:
            hold = verify(folder / trial, inputs / f"{trial}{tp}.json", tp, backend)
            assert not combined.keys() & hold.keys()
            combined.update(hold)
        assert combined and all(k.startswith(arch + "/") for k in combined)
        if backend == "wmma":
            assert set(combined) == {f"{arch}/{m}/shared" for m in wide.MS if m <= 2048}
        if backend == "ordered":
            for key, (plan,) in combined.items():
                assert int(key.split("/")[1]) <= (4 if arch == "gfx1201" else 5)
                assert plan["up"]["sigmoid"] == 3
                assert plan["up"].get("k_chunk", 8) == (16 if arch == "gfx1151" else 8)
                assert plan["down"].get("k_chunk", 8) == 8
        target = folder / "hold.json"
        if check or target.exists():
            assert combined == read(target)
        jobs[target] = combined
    return jobs


def snapshot(arch, backend, routes):
    dest = ROOT / ("lab" + arch[3:]) / "runs" / folder_name(backend)
    jobs = freeze(ROOT, arch, backend, dest)
    path = dest / "controls.json"
    control = routes.read_bytes()
    assert read(routes) and all(k.startswith(arch + "/") for k in read(routes))
    if path.exists():
        assert control == path.read_bytes()
    else:
        path.write_bytes(control)
    for out, job in jobs.items():
        if not out.exists():
            save(out, job)
        print(out, len(job), "scheduled")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("arch", choices=ARCHES)
    p.add_argument("backend", choices=("ordered", "wmma"))
    p.add_argument("--controls", type=Path)
    a = p.parse_args()
    snapshot(
        a.arch,
        a.backend,
        a.controls or ROOT / ("lab" + a.arch[3:]) / "rdna_linear/routes.json",
    )
