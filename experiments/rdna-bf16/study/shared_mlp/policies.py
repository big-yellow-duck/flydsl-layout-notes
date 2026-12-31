"""Reconcile shared expert evidence and runtime precedence across both SiLU modes."""

from argparse import ArgumentParser
from collections import Counter
import json
from . import evidence, wide_evidence
from hc_gated.evidence import write

ROOT = evidence.ROOT
ARCHES = evidence.ARCHES
MODES = wide_evidence.MODES


def label(rows):
    """Keep distinct experiments for one key, but count its default path once."""
    ordered = {
        r["key"]
        for r in rows
        if r.get("kernel_family") == "ordered" and r["status"] == "selected"
    }
    seen = set()
    for r in rows:
        family = r.setdefault("kernel_family", "dot")
        assert family in ("dot", "wmma", "ordered")
        key = r["key"]
        sig = (family, key)
        assert sig not in seen, sig
        seen.add(sig)
        r["policy"] = (
            "independent"
            if r["status"] != "selected"
            else "throughput"
            if family == "dot" and key in ordered
            else "auto"
        )
    active = Counter(r["key"] for r in rows if r["policy"] == "auto")
    assert all(count == 1 for count in active.values())
    assert set(active) == {r["key"] for r in rows if r["status"] == "selected"}


def active(rows, policy="auto"):
    assert policy in ("auto", "throughput")
    return {
        r["key"]: json.loads(r["spec"])
        for r in rows
        if r["status"] == "selected"
        and (
            r["policy"] == "auto"
            if policy == "auto"
            else r["kernel_family"] != "ordered"
        )
    }


def expected(root, arches, policy):
    live = {}
    for a in arches:
        base = root / f"lab{a[3:]}/rdna_linear"
        files = ["shared_routes.json", "shared_wmma_routes.json"]
        if policy == "auto":
            files.append("shared_ordered_routes.json")
        for f in files:
            table = json.loads((base / f).read_bytes())
            assert all(k.split("/")[0] == a for k in table)
            live.update(table)
    return live


def load(root=ROOT, strict=True, arches=ARCHES):
    result = {
        "hip": evidence.load(root, strict, arches),
        "compiled": [
            r for arch in arches for r in evidence.compiled(root, arch, strict=strict)
        ],
    }
    for family in ("wmma", "ordered"):
        rows = wide_evidence.load(root, strict, arches, family)
        for mode in MODES:
            result[mode].extend(rows[mode])
    for rows in result.values():
        label(rows)
        rows.sort(
            key=lambda r: (r["arch"], int(r["tp"]), int(r["m"]), r["kernel_family"])
        )
        if strict:
            for policy in ("auto", "throughput"):
                assert active(rows, policy) == expected(root, arches, policy), policy
    return result


def publish(data, root=ROOT):
    write(root / "shared_mlp" / "results.csv", data["hip"])
    write(root / "shared_mlp" / "compiled_results.csv", data["compiled"])


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--arch", choices=ARCHES, action="append")
    p.add_argument("--preview", action="store_true")
    a = p.parse_args()
    result = load(ROOT, not a.preview, a.arch or ARCHES)
    for mode, group in result.items():
        for isa in a.arch or ARCHES:
            cases = [r for r in group if r["arch"] == isa]
            print(
                mode,
                isa,
                len(active(cases)),
                "auto",
                len(active(cases, "throughput")),
                "throughput",
                len({r["key"] for r in cases}),
                "reviewed",
            )
    if not a.arch and not a.preview:
        publish(result)
