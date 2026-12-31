"""Recompute two-rank matched controls. No timing in this file changes a route."""

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path
from integration.bench_heads import result
from .search import SIZES

ROOT = Path(__file__).resolve().parents[1]


def check(path, arch):
    rows = {}
    metadata = None
    for r in map(json.loads, path.read_text().splitlines()):
        meta = r["metadata"]
        if metadata is None:
            metadata = meta
        assert meta == metadata and meta["arch"] == arch
        assert len({tuple(v["bus"]) for v in meta["ranks"]}) == 2
        assert meta["rounds"] >= 24 and meta["rounds"] % 6 == 0
        assert SIZES[r["id"]] == (r["n"], r["k"]) and r["id"] in (127, 142)
        assert len(r["checks"]) == 2
        for p in ("post", "pre"):
            assert sum(v[p]["rows"] for v in r["checks"]) == r["m"] * (
                2 if r["collective"] == "all_gather" else 1
            )
            assert max(v[p]["rel_l2"] for v in r["checks"]) < 2e-5
        blocks = r["blocks"]
        expected = {"stock_vs_after"}
        if r["fused"] != "None":
            expected.update(["stock_vs_before", "after_vs_before"])
        assert set(blocks) == expected
        for block in blocks.values():
            rank = block["ranks"]
            assert len(rank) == 2
            critical = {}
            for cond in ("evicted", "repeated"):
                for part in rank:
                    vecs = part[cond]
                    assert len(vecs) == 3
                    assert all(
                        min(seq) > 0 and len(seq) == meta["rounds"] for seq in vecs
                    )
                critical[cond] = [
                    [max(pair) for pair in zip(i, j)]
                    for i, j in zip(rank[0][cond], rank[1][cond])
                ]
            summary = result(critical["evicted"], critical["repeated"])
            assert summary == block["summary"]
            assert all(v["pass"] for v in summary.values()) == block["passed"]
        key = r["id"], r["m"]
        assert key not in rows
        rows[key] = r
    assert rows
    return metadata, rows


def check_installed(dest, truth, baseline):
    path = dest / "active.jsonl"
    rows = list(map(json.loads, path.read_text().splitlines()))
    lookup = {(r["id"], r["m"]): r["active_path"] for r in truth}
    assert len(rows) == len(lookup) == 28
    meta = rows[0]["metadata"]
    assert meta["active"] and meta["guarded"] and meta["seed"] != baseline["seed"]
    assert all(meta[k] == baseline[k] for k in ("arch", "ranks", "hashes"))
    errors = []
    for r in rows:
        assert r["metadata"] == meta
        expected = lookup.pop((r["id"], r["m"]))
        assert r["collective"] == expected
        assert sorted(v["rank"] for v in r["checks"]) == [0, 1]
        for v in r["checks"]:
            assert v["used"] == ([expected] if expected != "stock" else [])
            assert v["rows"] == r["m"] and v["changed_argmax"] == 0
            assert v["rel_l2"] == 0 if expected == "stock" else v["rel_l2"] < 2e-5
            errors.append(v["rel_l2"])
    assert not lookup
    print(
        meta["arch"], len(rows), "live policy checks, maximum relative L2", max(errors)
    )


def audit(arch, dest, *, guarded=False, verify=False, active=False):
    name = "guarded" if guarded else "tp"
    (first, a), (second, b) = [check(dest / f"{name}{i}.jsonl", arch) for i in (0, 1)]
    assert all(bool(meta.get("guarded")) == guarded for meta in (first, second))
    tables = {}
    for kind in ("logits", "capped"):
        path = dest.parents[1] / "rdna_linear" / f"{kind}_eager_routes.json"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == first["hashes"][kind], (
            f"Stale rank-local table {path}"
        )
        tables[kind] = json.loads(path.read_bytes())
    if guarded:
        assert set(a) == {
            (sid, m)
            for sid in (127, 142)
            for m in (*range(1, 9), 16, 32, 64, 128, 256, 512)
        }

    assert first["seed"] != second["seed"] and first["reverse"] != second["reverse"]
    assert first["ranks"] == second["ranks"] and first["hashes"] == second["hashes"]
    assert a.keys() == b.keys()
    output = []
    for key in sorted(a):
        parts = [a[key], b[key]]
        assert all(a[key][k] == b[key][k] for k in ("raw", "fused", "collective"))
        sid, m = key
        n, k = SIZES[sid]
        dims = f"{arch}/{m}/{n}/{k}/{k}"
        assert (a[key]["raw"] != "None") == (dims in tables["logits"])
        assert (a[key]["fused"] != "None") == (dims in tables["capped"])
        if guarded:
            assert a[key]["collective"] == "all_gather"
        row = dict(
            arch=arch,
            guarded=guarded,
            id=sid,
            m=m,
            n_per_rank=n,
            k=k,
            collective=a[key]["collective"],
            plain=a[key]["raw"] != "None",
            capped=a[key]["fused"] != "None",
            rounds=min(first["rounds"], second["rounds"]),
        )
        for field in ("post", "pre"):
            vals = [rank[field] for r in parts for rank in r["checks"]]
            row[field + "_rel_l2"] = max(v["rel_l2"] for v in vals)
            # Each all-gather returns the same complete logits on both ranks.
            row[field + "_argmax_changes"] = sum(
                max(rank[field]["changed_argmax"] for rank in r["checks"])
                for r in parts
            )
        for tag in ("stock_vs_after", "stock_vs_before", "after_vs_before"):
            samples = [r["blocks"][tag] for r in parts if tag in r["blocks"]]
            if not samples:
                continue
            assert len(samples) == 2
            ok = all(s["passed"] for s in samples)
            row[tag + "_pass"] = ok
            for cond, suffix in [("evicted", ""), ("repeated", "_warm")]:
                stats = [s["summary"][cond] for s in samples]
                base = statistics.mean(q["base_us"] for q in stats)
                test = statistics.mean(q["fly_us"] for q in stats)
                row[tag + suffix + "_control_us"] = base
                row[tag + suffix + "_candidate_us"] = test
                row[tag + suffix + "_saved_pct"] = 100 * (1 - test / base)
                row[tag + suffix + "_min_saved_pct"] = min(
                    q["min_saved_pct"] for q in stats
                )
        row["post_beats_stock"] = (
            row["stock_vs_after_pass"] and row["post_argmax_changes"] == 0
        )
        row["pre_beats_both"] = bool(
            row.get("stock_vs_before_pass")
            and row.get("after_vs_before_pass")
            and row["pre_argmax_changes"] == 0
        )
        if guarded:
            row["active_path"] = (
                "pre"
                if row["pre_beats_both"]
                else "post"
                if row["plain"] and row["post_beats_stock"]
                else "stock"
            )
        output.append(row)
    if guarded:
        for k in (2304, 4608):
            ms = tuple(
                sorted(r["m"] for r in output if r["k"] == k and r["pre_beats_both"])
            )
            print((arch, k), ms)
            if verify:
                from integration.inkling_logits import TP2_ROWS, TP2_STOCK

                stock = tuple(
                    sorted(
                        r["m"]
                        for r in output
                        if r["k"] == k and r["active_path"] == "stock" and r["plain"]
                    )
                )
                assert TP2_STOCK.get((arch, k), ()) == stock

                assert TP2_ROWS.get((arch, k), ()) == ms
    if active:
        assert guarded
        check_installed(dest, output, first)
    import io

    out = io.StringIO()
    if output:
        w = csv.DictWriter(
            out, fieldnames=list(dict.fromkeys(k for r in output for k in r))
        )
        w.writeheader()
        w.writerows(output)
    path = dest / ("tp.csv" if guarded else "tp_pilot.csv")
    if verify:
        assert path.read_bytes() == out.getvalue().encode(), path
    else:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(out.getvalue())
        tmp.replace(path)
    if guarded:
        counts = {
            k: sum(r["active_path"] == k for r in output)
            for k in ("pre", "post", "stock")
        }
        assert sum(counts.values()) == len(output)
        print(
            arch,
            len(output),
            "shapes",
            counts["pre"] + counts["post"],
            "selected",
            counts["pre"],
            "before all-gather",
            counts["post"],
            "after all-gather",
            counts["stock"],
            "stock",
        )
    else:
        print(
            arch,
            len(output),
            "trial shapes",
            sum(r["post_beats_stock"] for r in output),
            "post beats stock",
            sum(r["pre_beats_both"] for r in output),
            "pre beats both (possibly overlapping)",
        )
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arches", nargs="+", choices=["gfx1100", "gfx1201"])
    p.add_argument(
        "--guarded",
        action="store_true",
        help="Check the actual two-rank worker order and replace tp.csv",
    )
    p.add_argument(
        "--check",
        action="store_true",
        help="Verify the exported CSV and guarded worker policy without writing",
    )
    p.add_argument(
        "--active",
        action="store_true",
        help="Validate independent recorded selections for both ranks",
    )
    a = p.parse_args()
    for arch in a.arches:
        audit(
            arch,
            ROOT / ("lab" + arch[3:]) / "runs/capped",
            guarded=a.guarded,
            verify=a.check,
            active=a.active,
        )
