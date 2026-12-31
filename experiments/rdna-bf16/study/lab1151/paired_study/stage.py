"""Rebuild an isolated worker package from a frozen bundle plus new APU pair tables.

No runtime code is taken from the live checkout. A changed dense baseline is
allowed only when every selected pair has been measured against that baseline.
"""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from adapter import MODULES, adapt

from review import PAIRS, F, R, obj, publish, reference, save, sha

ARCH = "lab1151/rdna_linear/"
PREFIX = "rdna-bf16/"


def manifest(files):
    return "".join(
        f"{hashlib.sha256(files[name]).hexdigest()}  {name}\n"
        for name in sorted(files)
        if name != "SHA256SUMS"
    ).encode()


def baseline(bundle):
    files = {}
    with ZipFile(bundle) as archive:
        for member in archive.namelist():
            name = member.removeprefix(PREFIX)
            assert member.startswith(PREFIX) and name and name not in files
            assert not name.startswith("/") and ".." not in PurePosixPath(name).parts
            files[name] = archive.read(member)
    assert files["SHA256SUMS"] == manifest(files)
    return files


def install(destination, files):
    # Rechecking a prior stage must never silently change its code or evidence.
    destination.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        path = destination / name
        assert path.resolve().is_relative_to(destination.resolve())
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            assert path.read_bytes() == content, f"Changed staged file {path}"
        else:
            with path.open("xb") as out:
                out.write(content)
    assert {
        p.relative_to(destination).as_posix()
        for p in destination.rglob("*")
        if p.is_file()
    } == files.keys()


def verify(destination):
    env = dict(
        os.environ,
        ROCR_VISIBLE_DEVICES="",
        CUDA_VISIBLE_DEVICES="",
        HIP_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    for cmd in (
        ["preflight.py", *(ARCH + f + "_pair_routes.json" for f in PAIRS)],
        ["verify_routes.py"],
    ):
        subprocess.run(
            [sys.executable, "-I", "-B", *cmd], cwd=destination, check=True, env=env
        )


def audit(folder, routes, bundle):
    """Recompute admission from the raw runs before exercising a staged table."""
    rows = list(csv.DictReader((folder / "decisions.csv").read_text().splitlines()))
    assert len(rows) == len({row["key"] for row in rows})
    selected = {r["key"]: r for r in rows if r["selected"] == "1"}
    versions = {sha(p): p for p in (routes, R / "isa_base/routes.json")}
    sources = {}
    for run in sorted({r["evidence"] for r in selected.values()}):
        active = {k: r for k, r in selected.items() if r["evidence"] == run}
        (digest,) = {r["routes_hash"] for r in active.values()}
        (runner,) = {r["sources_hash"] for r in active.values()}
        assert obj(F / f"{run}.confirm0.sources.json")["base_sha256"] == sha(bundle)
        publish(argparse.Namespace(run=run, routes=versions[digest]))
        table = F / run / "decisions.csv"
        proven = {r["key"]: r for r in csv.DictReader(table.read_text().splitlines())}
        for key, row in active.items():
            assert all(row[name] == v for name, v in proven[key].items()), key
            assert row["decision"] == "rotation_pass"
        sources[run] = {
            "routes": digest,
            "runner": runner,
            "keys": sorted(active),
            "decisions": sha(table),
            "raw": {
                f"{stage}{i}": sha(F / f"{run}.{stage}{i}.jsonl")
                for stage in ("confirm", "rotate")
                for i in range(2)
            },
        }
    assert sources
    save(folder / "stage_evidence.json", sources)


def stage(folder, routes, bundle, with_adapter=False):
    destination = folder / "stage"
    tables = {name: folder / f"{name}_pair_routes.json" for name in PAIRS}
    selected = {}
    controls = obj(routes)
    decisions = {
        r["key"]: r
        for r in csv.DictReader((folder / "decisions.csv").read_text().splitlines())
    }
    originals = baseline(bundle)
    files = originals.copy()
    for name, table in tables.items():
        for key, spec in obj(table).items():
            r = decisions[key]
            assert r["selected"] == "1" and r["family"] == name and key not in selected
            assert json.loads(r["spec"]) == spec
            assert json.loads(r["prior"]) == reference(key, controls)
            assert spec["config"]["kernel"] == r["kind"]
            assert with_adapter or r["kind"] not in MODULES, (
                "Experimental shape requires separate adapter review"
            )
            selected[key] = spec
        files[ARCH + table.name] = table.read_bytes()
    assert selected and selected.keys() == {
        k for k, r in decisions.items() if r["selected"] == "1"
    }
    dense = ARCH + "routes.json"
    if json.loads(files[dense]) != controls:
        files[dense] = routes.read_bytes()
    approved = (
        adapt(files, [decisions[key] for key in selected]) if with_adapter else {}
    )
    files.update(approved)
    files["SHA256SUMS"] = manifest(files)
    changed = sorted(name for name in files if files[name] != originals.get(name))
    assert set(changed) <= {
        "SHA256SUMS",
        dense,
        *approved,
        *(ARCH + t.name for t in tables.values()),
    }
    install(destination, files)
    save(
        folder / "stage_delta.json",
        {
            "base_sha256": sha(bundle),
            "routes_sha256": sha(routes),
            "selected": len(selected),
            "changes": {name: sha(destination / name) for name in changed},
            "unchanged_count": len(files) - len(changed),
        },
    )
    print("Staged", len(selected), "keys", changed, flush=True)
    verify(destination)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    p.add_argument("--routes", type=Path, default=R / "isa_base/routes.json")
    p.add_argument("--base", type=Path, default=F / "base.zip")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--with-adapter", action="store_true")
    a = p.parse_args()
    if a.audit:
        audit(F / a.run, a.routes, a.base)
    stage(F / a.run, a.routes, a.base, a.with_adapter)
