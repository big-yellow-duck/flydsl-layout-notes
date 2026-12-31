"""Rebuild or verify the BF16 shape notes. Python 3.10+, CPU only."""

import argparse
import csv
import gzip
import io
import json
import runpy
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import inkling
import qwen_trace
import weights
from qwen_trace import QWEN, read_rows

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent / "flydsl-layout-notes/experiments"
SKINNY = EXPERIMENTS / "rdna4-bf16-skinny"
BENCH = HERE.parent / "vllm-rdna3-nvfp4/benchmarks/kernels/weight_shapes.py"
QUEUE = EXPERIMENTS / "qwen4-bf16-comparison/routing/results/queue1"
MS = (1, 2, 4, 5, 6, 7, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
FIRST = ("gdn_qkvz", "attn_out", "qsa_qkv", "lm_head")
# Only TP2 projections whose partitioning is straightforward in the source.
TP2 = {
    "gdn_qkvz": "column",
    "gdn_ba": "column",
    "qsa_qkv": "column",
    "attn_out": "row",
    "lm_head": "column",
}


def shape(r):
    return int(r["k"]), int(r["n"])


def catalog():
    shapes = {shape(r): r for r in read_rows(SKINNY / "shapes.csv")}
    published = list(read_rows(SKINNY / "winners.csv"))
    allowed = {(shape(r), int(r["m"])) for r in published}
    assert len(allowed) == len(published)
    results = defaultdict(dict)
    for r in read_rows(SKINNY / "baseline.csv"):
        kn = shape(r)
        m = int(r["m"])
        assert all(r[a] == shapes[kn][a] for a in ("id", "kind", "source"))
        assert m not in results[kn]
        results[kn][m] = r
        if r["route"] == "vllm":
            assert (kn, m) not in allowed
        else:
            allowed.remove((kn, m))
            assert r["gpu"] != r["validation_gpu"] and int(r["validation_wins"]) >= 18
            measured = 100 * (
                1 - float(r["validation_flydsl_us"]) / float(r["validation_vllm_us"])
            )
            assert abs(measured - float(r["selected_saved_pct"])) < 0.002
    assert not allowed and len(shapes) == len(results) == 109
    assert all(tuple(sorted(v)) == MS for v in results.values())
    assert len(published) == 951
    return shapes, results


def by_m(results):
    rows = []
    for m in MS:
        summary = {"m": m}
        for kind in ("dense", "head"):
            cases = [v[m] for v in results.values() if v[m]["kind"] == kind]
            gains = [
                float(r["selected_saved_pct"]) for r in cases if r["route"] != "vllm"
            ]
            summary[kind + "_selected"] = len(gains)
            summary[kind + "_fallback"] = len(cases) - len(gains)
            summary[kind + "_median_selected_pct"] = (
                round(statistics.median(gains), 3) if gains else ""
            )
        rows.append(summary)
    return rows


def queue():
    counts = Counter()
    with gzip.open(QUEUE / "steps.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            counts[r["phase"], int(r["m"])] += 1
    assert counts == Counter(
        {
            (r["phase"], int(r["m"])): int(r["steps"])
            for r in read_rows(QUEUE / "by_m.csv")
        }
    )
    totals = Counter()
    for (phase, _), count in counts.items():
        totals[phase] += count
    rows = []
    for (phase, m), count in sorted(counts.items()):
        rows.append(
            dict(
                phase=phase,
                m=m,
                steps=count,
                rows=count * m,
                pct_phase_steps=round(count * 100 / totals[phase], 4),
                on_gfx1201_grid=m in MS,
                hypothetical_decode_bucket_max8=next(
                    (b for b in (1, 2, 4, 8) if b >= m), ""
                )
                if phase == "decode"
                else "",
            )
        )
    return rows


def shapes_to_try(shapes, results, inkling_rows):
    # Work in (K, N) everywhere, including keys from the upstream (N, K) CSV.
    models = defaultdict(list)
    registry = runpy.run_path(str(BENCH))["WEIGHT_SHAPES"]
    for name, entries in registry.items():
        for (k, n), d in entries:
            for tp in (1, 2):
                kn = k // (1 if d else tp), n // (tp if d else 1)
                alias = f"{name} TP{tp}"
                assert alias in shapes[kn]["source"].split(" | ")
                if alias not in models[kn]:
                    models[kn].append(alias)
    qwen = {dims[:2]: role for role, dims in QWEN.items()}
    assert len(qwen) == len(QWEN)
    variants = defaultdict(list)
    for role, axis in TP2.items():
        k, n, _ = QWEN[role]
        kn = (k // 2, n) if axis == "row" else (k, n // 2)
        variants[kn].append("Qwen4 TP2 derived " + role)
    variants[5120, 248320].append("QUASAR Qwen3.8-27B BF16 head")
    variants[5120, 96].append("NVIDIA Qwen3.8-27B QAD merged BA")
    variants[6656, 1664].append("Muse Glimmer assistant kernel projection")
    # Transfer only geometry from the FP8 study, never dtype or timings.
    fp8 = defaultdict(list)
    for model in json.loads(
        (EXPERIMENTS / "fp8-w8a16-rdna3/gfx1151/models.json").read_text()
    ).values():
        for name, d in model["cases"].items():
            fp8[shape(d)].append(model["model"] + " " + name)
    inkling_roles = defaultdict(list)
    for r in inkling_rows:
        inkling_roles[shape(r)].append(r)
    targets = []
    for kn in sorted(
        set(shapes) | set(qwen) | set(variants) | set(fp8) | set(inkling_roles)
    ):
        k, n = kn
        ink = inkling_roles.get(kn, [])
        ink_scopes = {r["scope"] for r in ink}
        role = qwen.get(kn, "")
        s = shapes.get(kn, {})
        trials = results.get(kn, {})
        wins = [str(m) for m in MS if m in trials and trials[m]["route"] != "vllm"]
        losses = [str(m) for m in MS if m in trials and trials[m]["route"] == "vllm"]
        if role in FIRST:
            tier = "0-first"
        elif role in ("router", "shared_scalar_gate"):
            tier = "3-protect"
        elif (
            role
            or kn in variants
            or "target" in ink_scopes
            or len(models.get(kn, [])) >= 3
            or s.get("source", "").startswith("Qwen3-")
        ):
            tier = "1-next"
        elif s:
            tier = "2-catalog"
        elif ink_scopes & {"DSpark", "MTP"}:
            tier = "2-draft"
        elif ink_scopes:
            tier = "3-protect"
        else:
            tier = "4-geometry-only"
        targets.append(
            dict(
                tier=tier,
                k=k,
                n=n,
                bf16_mib=round(2 * k * n / 2**20, 5),
                gfx11_standard_loader_row_stride=k + (64 if k % 1024 == 0 else 0),
                qwen4_tp1=role,
                unfused_calls_per_forward=QWEN[role][2] if role else "",
                inkling=" | ".join(
                    f"{r['model']} TP{r['tp']} {r['scope']} {r['role']}" for r in ink
                ),
                derived_or_other_bf16=" | ".join(variants.get(kn, [])),
                gfx1201_coverage="measured" if s else "untested",
                gfx1201_selected_m=" ".join(wins),
                gfx1201_fallback_m=" ".join(losses),
                catalog_id=s.get("id", ""),
                catalog_kind=s.get("kind", ""),
                vllm_model_tp_entries=len(models.get(kn, [])),
                catalog_source=s.get("source", ""),
                fp8_geometry_only=" | ".join(fp8.get(kn, [])),
            )
        )
    return sorted(
        targets,
        key=lambda x: (
            x["tier"],
            FIRST.index(x["qwen4_tp1"]) if x["qwen4_tp1"] in FIRST else len(FIRST),
            -x["vllm_model_tp_entries"],
            x["k"],
            x["n"],
        ),
    )


def sweep_shapes(shapes, targets):
    """Keep the measured IDs intact, including the two real Qwen3 head cases."""
    rows = list(shapes.values())
    for target in targets:
        if target["tier"] not in ("0-first", "1-next") or shape(target) in shapes:
            continue
        k, n = shape(target)
        source = " | ".join(
            filter(
                None,
                (
                    "Qwen4 TP1 " + target["qwen4_tp1"] if target["qwen4_tp1"] else "",
                    target["derived_or_other_bf16"],
                    target["inkling"],
                ),
            )
        )
        assert source
        rows.append(
            dict(
                id=len(rows),
                n=n,
                k=k,
                kind="head" if "lm_head" in source else "dense",
                source=source,
            )
        )
    assert all(int(r["id"]) == i for i, r in enumerate(rows))
    assert len(set(map(shape, rows))) == len(rows)
    return rows


def first_pass(trace, results):
    runs = []
    for role in FIRST:
        k, n, _ = QWEN[role]
        for m in (1, 2, 4, 8):
            (r,) = [
                t
                for t in trace
                if t["marker"] == f"decode_b{m}_n512" and t["role"] == role
            ]
            test = results.get((k, n), {}).get(m, {})
            route = test.get("route", "untested")
            runs.append(
                dict(
                    role=role,
                    m=m,
                    n=n,
                    k=k,
                    per_step=r["calls_per_step"],
                    bf16_weight_mib_per_step=2 * k * n * r["calls_per_step"] / 2**20,
                    gfx1151_observed="wvSplitK" if r["wvSplitK_per_step"] else "Cijk",
                    gfx1151_grbm_share_pct=r["grbm_share_pct"],
                    gfx1151_fetch_share_pct=r["fetch_share_pct"],
                    gfx1201_contiguous_route=route,
                    gfx1201_selected_saved_pct=test.get("selected_saved_pct", "")
                    if route != "vllm"
                    else "",
                )
            )
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="fail on differences, leave CSVs unchanged"
    )
    parser.add_argument(
        "--read-headers",
        action="store_true",
        help="reread all six pinned local snapshots",
    )
    parser.add_argument(
        "--read-traces", action="store_true", help="reclassify saved GPU traces"
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O to keep the integrity checks")
    tables = {}
    if args.read_headers:
        tables["checkpoints"] = weights.extract()
    else:
        weights.validate(list(read_rows(HERE / "checkpoints.csv")))
    if args.read_traces:
        trace = tables["projections"] = qwen_trace.extract()
    else:
        trace = list(read_rows(HERE / "projections.csv"))
        for r in trace:
            for key in ("calls_per_step", "wvSplitK_per_step"):
                r[key] = int(r[key])
    shapes, results = catalog()
    tables["inkling"] = inkling.extract(shapes)
    tables.update(
        targets=shapes_to_try(shapes, results, tables["inkling"]),
        first_pass=first_pass(trace, results),
        gfx1201_by_m=by_m(results),
        queue_rows=queue(),
    )
    tables["sweep_shapes"] = sweep_shapes(shapes, tables["targets"])
    for name, records in tables.items():
        output = io.StringIO()
        w = csv.DictWriter(output, fieldnames=list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)
        data = output.getvalue().encode()
        path = HERE / (name + ".csv")
        if args.check:
            assert path.read_bytes() == data, path.name + " differs"
        else:
            path.write_bytes(data)
        print("verified" if args.check else "wrote", path.name, len(records))


if __name__ == "__main__":
    main()
