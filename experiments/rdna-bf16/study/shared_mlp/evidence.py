"""Rebuild shared-expert timing results and check release tables and worker traces."""

import argparse
import csv
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
from types import SimpleNamespace
from .review import records, publish
from .counters import report
from .playoff import compare, nominate
from .compiled import freeze as native_plan, signature as native_signature
from hc_gated.review import packed

ROOT = Path(__file__).resolve().parents[1]
ARCHES = ("gfx1100", "gfx1151", "gfx1201")


def signatures(directory, source, name="hold.json"):
    paths = [source / "bench.py", source / "kernels.py"]
    if (source / "packed.py").is_file():
        paths.append(source / "packed.py")
    paths.extend([directory / name, directory.parent / "controls.json"])
    return sha256(b"".join(p.read_bytes() for p in paths)).hexdigest()


def validate_stage(arch, tp, base, controls, source):
    folder = base / f"tp{tp}"
    plan = json.loads((folder / "hold.json").read_bytes())
    assert set(plan) == {f"{arch}/{m}/shared" for m in range(1, 9)}
    pairs = {
        kind: [folder / f"{label}{j}.jsonl" for j in (0, 1)]
        for kind, label in (("single", "single"), ("runs", "rotate"))
    }
    digest = signatures(folder, source)
    for paths in pairs.values():
        for j, path in enumerate(paths):
            for r in records(path):
                assert r["source_sha"] == digest, (path, r["source_sha"], digest)
                assert r["tp"] == tp and r["rank"] == (j if tp == 2 else 0)
                if arch in ("gfx1201", "gfx1151"):
                    assert r["weights"] == bool(j)
                if arch == "gfx1151" and tp == 1:
                    assert r["actual"] == bool(j)
    args = SimpleNamespace(
        **pairs, verify=True, routes=controls, csv=folder / "results.csv"
    )
    with redirect_stdout(io.StringIO()):
        routes = publish(args, plan)
    assert routes == json.loads((folder / "routes.json").read_bytes())
    with args.csv.open() as f:
        data = list(csv.DictReader(f))
    assert len(data) == 8
    return routes, data


def isa_map(root, arch, tp):
    folder = root / "lab1151" / "runs" / "shared" / arch
    names = ["tp1_new" if tp == 1 else "base2", "packed" + str(tp)]
    out = {}
    for name in names:
        for row in records(folder / (name + ".isa.jsonl")):
            if row["accepted"]:
                assert not any(
                    row[k]
                    for k in (
                        "private_segment_fixed_size",
                        "scratch",
                        "sgpr_spill_count",
                        "vgpr_spill_count",
                    )
                )
                assert row["dot"] > 0 and row["wavefront_size"] == 32
                key = (row["key"], packed(row["config"]))
                assert key not in out
                out[key] = row
    return out


def replacements(root, arch, tp, base, controls, active, rows):
    folder = base / f"tp{tp}"
    source = root / "lab1151/runs/shared/v3"
    promo = base / "promo"
    trial = promo / f"tp{tp}"
    if not (trial / "results.csv").exists():
        return active, rows
    plan = folder / "challenge.json"
    screen = SimpleNamespace(
        tp=tp,
        plan=root / "lab1151" / "runs" / "shared" / arch / f"packed{tp}.json",
        before=folder / "hold.json",
        base=None,
        runs=[folder / f"packed{i}.jsonl" for i in (0, 1)],
    )
    challenge = SimpleNamespace(
        plan=plan,
        tp=tp,
        runs=[folder / f"c_rotate{i}.jsonl" for i in (0, 1)],
        single=[folder / f"c_single{i}.jsonl" for i in (0, 1)],
    )
    digest = signatures(folder, source, "challenge.json")
    inputs = records(challenge.runs[0])
    assert len(inputs) == 8
    by_key = {r["key"]: r["control"] for r in inputs}
    for path in challenge.runs + challenge.single:
        for r in records(path):
            assert r["source_sha"] == digest and r["control"] == by_key[r["key"]]
    prior = json.loads(screen.before.read_bytes())
    with redirect_stdout(io.StringIO()):
        assert json.loads(plan.read_bytes()) == nominate(screen)
        frozen = compare(challenge)
        assert json.loads((trial / "hold.json").read_bytes()) == frozen
    newer, updates = validate_stage(arch, tp, promo, controls, source)
    improved = {}
    for row in updates:
        key = row["key"]
        label = f"{arch}/{row['m']}/shared"
        assert by_key[label] == json.loads(row["prior"])
        if key in newer and frozen[label] != prior[label]:
            assert newer[key] == frozen[label][0]
            improved[key] = row
            active[key] = newer[key]
            row["path"] = str((trial / "results.csv").relative_to(root))
    return active, [improved.get(r["key"], r) for r in rows]


def rebuild(root, arch, controls):
    lab = root / ("lab" + arch[3:])
    base = lab / "runs" / "shared_mlp"
    data = []
    old = {}
    for tp in (1, 2):
        source = (
            root / "shared_mlp"
            if arch == "gfx1151"
            else root / "lab1151" / "runs" / "shared" / "v2"
        )
        active, rows = validate_stage(arch, tp, base, controls, source)
        active, rows = replacements(root, arch, tp, base, controls, active, rows)
        old.update(active)
        images = isa_map(root, arch, tp)
        for r in rows:
            for stage, choice in json.loads(r["spec"]).items():
                if choice is not None:
                    m = r["m"]
                    obj = images[f"{arch}/{m}/{stage}", packed(choice)]
                    r[stage + "_isa"] = obj["digest"]
                    r[stage + "_vgpr"] = obj["vgpr_count"]
            r.setdefault(
                "path", str((base / f"tp{tp}" / "results.csv").relative_to(root))
            )
            data.append(r)
    return old, data


def inspect(root, arch, strict=True):
    lab = root / ("lab" + arch[3:])
    base = lab / "runs" / "shared_mlp"
    tables = lab / "rdna_linear"
    selected = tables / "shared_routes.json"
    if not selected.is_file() and not strict:
        return []
    routes = json.loads(selected.read_bytes())
    old, data = rebuild(root, arch, tables / "routes.json")
    assert routes == old, (arch, "shared dispatches do not match qualified controls")
    if strict and routes:
        review_isa(base, routes, data)
        trace(root, arch, routes, data, base / "profile")
    return data


def review_isa(base, routes, data):
    records_by_key = {}
    for record in records(base / "final.isa.jsonl"):
        key = record["key"], record["stage"], record["fp32_silu"]
        assert key not in records_by_key
        assert record["dot"] > 0 and record["wavefront_size"] == 32
        assert not any(
            record[c]
            for c in (
                "vgpr_spill_count",
                "sgpr_spill_count",
                "private_segment_fixed_size",
                "scratch",
            )
        )
        records_by_key[key] = record
    for row in data:
        key = row["key"]
        if key not in routes:
            continue
        for stage, cfg in routes[key].items():
            if not cfg:
                continue
            record = records_by_key.pop((key, stage, False))
            assert cfg == record["spec"] and record["digest"] == row[stage + "_isa"], (
                key,
                record,
            )
            if stage == "up":
                precision = records_by_key.pop((key, stage, True))
                assert precision["spec"] == cfg
                row["compiled_up_isa"] = precision["digest"]
    assert not records_by_key, records_by_key.keys()


def trace(root, arch, routes, data, folder):
    if routes:
        counters = report(folder, arch, routes, check=True)
        observed = {}
        for log in folder.glob("*.log"):
            for l in log.read_text().splitlines():
                if l.startswith('{"shape":'):
                    row = json.loads(l)
                    key = arch + "/" + "/".join(map(str, row["shape"]))
                    assert (
                        key not in observed
                        and row["checks"] == 3
                        and 0 <= row["max_rel_l2"] < 0.008
                    )
                    observed[key] = row["max_rel_l2"]
        assert set(observed) == set(routes), (folder, set(routes) - set(observed))
        profiles = {(v["key"], v["method"]): v for v in counters}
        for row in data:
            key = row["key"]
            if key in routes:
                row["worker_max_l2"] = observed[key]
                row["trace"] = str((folder / "shared_by_shape.csv").relative_to(root))
                for method in ("stock", "independent", "worker"):
                    rec = profiles[key, method]
                    row[method + "_dispatches"] = rec["dispatches"]
                    row[method + "_waves"] = rec["SQ_WAVES_sum"]
    return data


def compiled(root, arch, *, write=False, strict=True, controls=None):
    lab = root / ("lab" + arch[3:])
    base = lab / "runs" / "shared_mlp"
    tables = lab / "rdna_linear"
    controls = controls or tables / "routes.json"
    selected = tables / "shared_routes.json"
    if not selected.exists() and not strict:
        return []
    routes = json.loads(selected.read_bytes())
    data = []
    approved = {}
    for tp in (1, 2):
        folder = base / "compiled" / f"tp{tp}"
        plan = native_plan(routes, arch, tp)
        if not plan:
            continue
        if not strict and not (folder / "results.csv").exists():
            continue
        assert plan == json.loads((folder / "hold.json").read_bytes())
        sha = native_signature(
            root / "shared_mlp", folder / "hold.json", base / "controls.json"
        )
        args = SimpleNamespace(
            single=[folder / f"single{i}.jsonl" for i in (0, 1)],
            runs=[folder / f"rotate{i}.jsonl" for i in (0, 1)],
            csv=folder / "results.csv",
            routes=controls,
            verify=not write,
            subset=True,
        )
        for paths in (args.runs, args.single):
            for i, path in enumerate(paths):
                for r in records(path):
                    assert r["tp"] == tp and r["rank"] == (i if tp == 2 else 0)
                    assert r["source_sha"] == sha, (path, r["source_sha"], sha)
                    assert r["activation"] == "compiled"
                    assert (
                        0
                        <= r["fp32_silu_differences"]
                        < r["rounded_silu_differences"]
                        <= r["elements"]
                    )
                    assert r["fp32_silu_differences"] <= max(2, r["elements"] // 1000)
                    if arch in ("gfx1201", "gfx1151"):
                        assert r["weights"] == bool(i)
        with redirect_stdout(io.StringIO()):
            kept = publish(args, plan)
        approved.update(kept)
        with args.csv.open() as stream:
            for row in csv.DictReader(stream):
                row["path"] = str(args.csv.relative_to(root))
                data.append(row)
    if strict:
        assert approved == routes, (
            arch,
            "compiled holdout missing",
            set(routes) - set(approved),
        )
        folder = base / "profile_compiled"
        assert sum(
            t.count("Activation mode compiled")
            for t in (f.read_text() for f in folder.glob("*.log"))
        ) == len(routes)
        trace(root, arch, routes, data, folder)
    return data


def load(root=ROOT, strict=True, arches=ARCHES):
    return [v for a in arches for v in inspect(root, a, strict)]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", choices=ARCHES, action="append")
    p.add_argument("--preview", action="store_true")
    p.add_argument("--compiled", action="store_true")
    p.add_argument("--refresh", action="store_true")
    p.add_argument("--controls", type=Path)
    a = p.parse_args()
    if a.compiled:
        assert (not a.controls or len(a.arch) == 1) and not (a.refresh and a.preview)
        data = [
            r
            for arch in a.arch or ARCHES
            for r in compiled(
                ROOT, arch, write=a.refresh, strict=not a.preview, controls=a.controls
            )
        ]
    else:
        assert not a.refresh and not a.controls
        data = load(strict=not a.preview, arches=a.arch or ARCHES)
    if not a.preview and not a.arch:
        from hc_gated.evidence import write

        write(
            ROOT
            / "shared_mlp"
            / ("dot_compiled_results.csv" if a.compiled else "dot_results.csv"),
            data,
        )
    for arch in a.arch or ARCHES:
        for tp in (1, 2):
            rows = [v for v in data if v["arch"] == arch and int(v["tp"]) == tp]
            print(
                arch,
                "TP",
                tp,
                sum(r["status"] == "selected" for r in rows),
                "of",
                len(rows),
                "profiled",
                sum("trace" in r for r in rows),
            )
