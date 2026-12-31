"""Reviewed BF16 shapes, including screens and decisions to keep a fallback."""

import csv
import json
from collections import defaultdict
from itertools import groupby, product
from math import isclose
from statistics import mean

import measurements

ARCHES = ("gfx1151", "gfx1100", "gfx1201")
# Layer count and the (main, auxiliary) shape IDs for TP1, then TP2.
PAIRS = {
    "gdn": (30, ((109, 115), (119, 114))),
    "qsa": (10, ((110, 116), (118, 116))),
}
CALLERS = {
    "vllm": "vLLM",
    "functional": "F.linear",
    "mm": "torch.mm",
    "logits": "FP32 head",
    "capped": "Fused cap",
}


def signature(row):
    return row["arch"], row["source"], row["mode"], row["key"]


def case_times(r, detail, decision, screen, ceiling):
    """Pair times only within one measured control. Keep screens and unknowns blank."""
    data = {}
    for prefix in ("", "warm_"):
        control = detail[prefix + "control_us"] if not screen else None
        # An unselected case is modeled at stock cost. The ordinary operator
        # may still pay a Python lookup, measured separately in serving.
        active = None
        if control and decision == "selected":
            active = detail[prefix + "active_us"]
        elif control and decision == "stock":
            active = control
        # For a fused-cap rejection with a raw FP32 win, the stock/fused
        # and raw/fused measurements have different controls. Do not divide
        # medians taken from those two separate races.
        data[prefix + "stock_us"] = control
        data[prefix + "policy_estimate_us"] = active
        data[prefix + "saved_pct"] = measurements.saved(control, active)
    if data["policy_estimate_us"]:
        data.update(
            measurements.reference(
                dict(r, active_us=data["policy_estimate_us"]), ceiling
            )
        )
    else:
        data.update(ideal_limit=None, reference_us=None, reference_pct=None)
    return data


def collect(rows, *, strict=True):
    """Join raw decisions to the exact selected keys. A missing review is unknown."""
    active = {signature(r): r for r in rows}
    assert len(active) == len(rows)
    records = {}
    ceilings = measurements.average()
    for arch in ARCHES:
        for path, r in measurements.evidence(arch[3:], strict=strict):
            source, selected, cfg, detail = measurements.extract(arch[3:], r)
            mode, key = r["mode"], r["key"]
            sig = arch, source, mode, key
            sid, m, n, k, stride = (int(r[c]) for c in ("id", "m", "n", "k", "stride"))
            shape = measurements.shapes[sid]
            assert key == f"{arch}/{m}/{n}/{k}/{stride}" and sig not in records, sig
            assert (n, k) == (int(shape["n"]), int(shape["k"])), sig
            assert source in CALLERS and mode in ("graph", "eager"), sig
            screen = r["status"] in ("stock_screen", "screen only")
            assert not (screen and selected), sig
            match = active.get(sig)
            if selected != bool(match) or (
                match and json.loads(cfg) != json.loads(match["config"])
            ):
                if strict:
                    raise ValueError(f"Unmatched result for {sig}")
                # A preview can land between a lab writing its report and routes.
                choice = "pending"
            elif match:
                choice = "selected"
            elif source == "capped" and (arch, "logits", mode, key) in active:
                match = active[arch, "logits", mode, key]
                choice = "plain"
            else:
                choice = "stock"
            records[sig] = {
                "arch": arch,
                "id": sid,
                "kind": shape["kind"],
                "model": shape["source"],
                "n": n,
                "k": k,
                "stride": stride,
                "source": source,
                "mode": mode,
                "m": m,
                "key": key,
                "stage": "screen" if screen else "validation",
                "decision": choice,
                "status": r["status"],
                "kernel": match["kernel"] if match and choice != "pending" else choice,
                "candidate_kernel": r.get("trial_kernel") or r.get("kernel"),
                "rounds": r["rounds"],
                "runs": detail["runs"],
                "evidence": path,
                **case_times(r, detail, choice, screen, ceilings[arch]),
            }
    if strict and active.keys() - records.keys():
        raise ValueError("Missing per-shape review for an active route")
    return sorted(
        records.values(),
        key=lambda r: (
            r["id"],
            r["source"],
            r["mode"],
            r["arch"],
            -r["stride"],
            r["m"],
        ),
    )


def write_csv(path, records):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def groups(records):
    """Line up each architecture's pitches from largest to smallest across modes."""
    layouts = defaultdict(set)
    sources = defaultdict(set)
    tested = defaultdict(list)
    for r in records:
        sid, src, arch, pitch = r["id"], r["source"], r["arch"], r["stride"]
        sources[sid].add(src)
        layouts[sid, src, arch].add(pitch)
        tested[sid, src, arch, pitch, r["mode"]].append(r)
    for shape in measurements.shapes:
        sid = int(shape["id"])
        for src in CALLERS:
            if src not in (sources[sid] or {"vllm"}):
                continue
            pitches = [sorted(layouts[sid, src, arch], reverse=True) for arch in ARCHES]
            modes = ("eager",) if src in measurements.heads else ("graph", "eager")
            for j in range(max(1, *map(len, pitches))):
                for mode in modes:
                    cells = []
                    for arch, layout in zip(ARCHES, pitches, strict=True):
                        pitch = layout[j] if j < len(layout) else None
                        cells.append((pitch, tested[sid, src, arch, pitch, mode]))
                    yield shape, src, mode, j, cells


def m_values(values):
    """Only compress consecutive integers. Preserve gaps in the measured grid."""
    parts = []
    for _, run in groupby(enumerate(sorted(set(values))), lambda p: p[1] - p[0]):
        group = [v for _, v in run]
        if len(group) >= 3:
            parts.append(f"{group[0]}–{group[-1]}")
        else:
            parts.extend(map(str, group))
    return ", ".join(parts)


def tp_results(root, rows, *, strict=True):
    """Read the two-rank audit, preserving the separately paired comparisons."""
    active = {signature(r) for r in rows}
    results = {}
    for arch in ("gfx1100", "gfx1201"):
        p = root / ("lab" + arch[3:]) / "runs/capped/tp.csv"
        if not p.is_file():
            continue
        with p.open() as f:
            for r in csv.DictReader(f):
                sid, m, n, k = (int(r[c]) for c in ("id", "m", "n_per_rank", "k"))
                shape = measurements.shapes[sid]
                assert sid in (127, 142) and r["arch"] == arch
                assert (n, k) == (int(shape["n"]), int(shape["k"]))
                assert r["collective"] in ("all_gather", "gather")
                key = f"{arch}/{m}/{n}/{k}/{k}"
                flags = {"True": True, "False": False, "1": True, "0": False}
                for field in ("plain", "capped", "post_beats_stock", "pre_beats_both"):
                    r[field] = flags[r[field]]
                r["guarded"] = flags[r.get("guarded") or "False"]
                if r["guarded"] and r["collective"] != "all_gather":
                    raise ValueError(f"Guarded TP2 route requires all-gather for {key}")
                post = flags[r["stock_vs_after_pass"]] and not int(
                    r["post_argmax_changes"]
                )
                pre = (
                    r["capped"]
                    and flags[r["stock_vs_before_pass"]]
                    and flags[r["after_vs_before_pass"]]
                    and not int(r["pre_argmax_changes"])
                )
                if (pre, post) != (r["pre_beats_both"], r["post_beats_stock"]):
                    raise ValueError(
                        f"TP2 decision disagrees with paired controls for {key}"
                    )
                if r["guarded"]:
                    expected = (
                        "pre" if pre else "post" if r["plain"] and post else "stock"
                    )
                    if r.get("active_path") != expected:
                        raise ValueError(
                            f"TP2 active path disagrees with guards for {key}"
                        )
                else:
                    # Older pilots exercised the original gather-then-cap worker.
                    r["active_path"] = "post"
                if strict:
                    for label, src in (("plain", "logits"), ("capped", "capped")):
                        if r[label] != ((arch, src, "eager", key) in active):
                            raise ValueError(
                                f"Rerun TP2 audit for changed {src} route {key}"
                            )
                tags = ["stock_vs_after"]
                if r["capped"]:
                    tags.extend(("stock_vs_before", "after_vs_before"))
                for tag in tags:
                    for suffix in ("", "_warm"):
                        prefix = tag + suffix
                        ref = float(r[prefix + "_control_us"])
                        candidate = float(r[prefix + "_candidate_us"])
                        pct = float(r[prefix + "_saved_pct"])
                        assert min(ref, candidate) > 0 and isclose(
                            pct, 100 * (1 - candidate / ref), abs_tol=1e-6
                        )
                assert (arch, sid, m) not in results
                results[arch, sid, m] = r
    return [results[k] for k in sorted(results)]


def pair_timings(row, state, selected):
    """Both samples already report µs per layer, including the rotation."""
    controls = []
    for run in (0, 1):
        prefix = f"run{run}_{state}_"
        stock, independent, pair, chosen = (
            float(row[prefix + label + "_us"])
            for label in ("stock", "independent", "trial", "chosen")
        )
        assert min(stock, independent, pair) > 0
        assert chosen == (pair if selected else independent)
        for name, baseline in (("stock", stock), ("independent", independent)):
            assert isclose(
                measurements.saved(baseline, chosen),
                float(row[prefix + "chosen_saved_pct_vs_" + name]),
                abs_tol=1e-6,
            )
        controls.append((stock, independent, pair, chosen))
    stock, independent, pair, chosen = map(mean, zip(*controls, strict=True))
    return (
        stock,
        independent,
        pair,
        measurements.saved(stock, chosen),
        measurements.saved(independent, chosen),
    )


def pair_results(root):
    """Audit joint graph entries without adding them to single-GEMM counts."""
    results = []
    for arch, family in product(ARCHES, PAIRS):
        rotation, targets = PAIRS[family]
        base = root / ("lab" + arch[3:])
        csv_path = base / f"runs/{family}_pair.csv"
        package = base / "rdna_linear"
        table = package / f"{family}_pair_routes.json"
        published = json.loads(table.read_bytes()) if table.is_file() else {}
        if not csv_path.is_file():
            if published:
                raise ValueError(f"Missing pair evidence for {table}")
            continue
        routes = json.loads((package / "routes.json").read_bytes())
        winners = {}
        seen = set()
        with csv_path.open() as f:
            for row in csv.DictReader(f):
                m, n, aux, k, s, b = (
                    int(row[c]) for c in ("m", "n", "aux", "k", "stride", "aux_stride")
                )
                key = f"{arch}/{m}/{n}/{aux}/{k}/{s}/{b}"
                assert row["mode"] == "graph" and key == row["key"] and key not in seen
                seen.add(key)
                sid, aux_id = int(row["id"]), int(row["aux_id"])
                assert (sid, aux_id) in targets
                assert k == 2048 and s == b and s in (2048, 2112)
                prior = []
                for idx, cols, pitch, label in (
                    (sid, n, s, "main"),
                    (aux_id, aux, b, "aux"),
                ):
                    assert int(measurements.shapes[idx]["n"]) == cols
                    ref = routes.get(f"{arch}/{m}/{cols}/{k}/{pitch}")
                    value = row["independent_" + label]
                    if ref != (None if value == "stock" else json.loads(value)):
                        raise ValueError(
                            f"Independent graph selector changed for {key}"
                        )
                    prior.append(ref["kernel"] if ref else "stock")
                selected = {"1": True, "0": False}[row["selected"]]
                layers = int(row["layers"])
                assert layers in (0, rotation) and (not selected or layers == rotation)
                expected = (
                    "pair"
                    if selected
                    else "independent_rotation"
                    if layers
                    else "independent_validation"
                )
                assert row["decision"] == expected
                trial = json.loads(row["trial_config"])
                orders = (
                    (0, 1, 2)
                    if family == "gdn"
                    else ((0, 1, 3, 4) if arch == "gfx1100" else (0, 1))
                )
                assert type(trial["order"]) is int and trial["order"] in orders
                if trial["order"] in (3, 4):
                    assert trial["config"]["kernel"] not in (
                        "pair_prefetch",
                        "stage_a",
                        "local_k",
                    )
                if selected:
                    assert trial == json.loads(row["config"])
                    winners[key] = trial
                states = ("read", "warm", "rotate") if layers else ("read", "warm")
                timing = {state: pair_timings(row, state, selected) for state in states}
                phases = ("isolated", "layer") if layers else ("isolated",)
                errors = [
                    max(
                        float(row[f"run{i}_{phase}_{name}_l2{suffix}"])
                        for i in (0, 1)
                        for phase in phases
                        for name in ("qkvz", "ba")
                    )
                    for suffix in ("", "_fp32")
                ]
                assert errors[0] < 0.006 and errors[1] < 0.003
                results.append(
                    {
                        "arch": arch,
                        "family": family.upper(),
                        "tp": "TP1" if (sid, aux_id) == targets[0] else "TP2",
                        "ids": f"{sid} + {aux_id}",
                        "layers": layers,
                        "m": m,
                        "stride": s,
                        "selected": selected,
                        "decision": expected,
                        "timing": timing,
                        "kernel": trial["config"]["kernel"],
                        "order": trial["order"],
                        "prior": prior,
                        "errors": errors,
                        "rounds": int(row["rounds"]),
                        "key": key,
                        "config": row["trial_config"],
                        "evidence": row["evidence"],
                        "rotation": row["rotation_evidence"],
                    }
                )
        if winners != published:
            raise ValueError(f"Pair routing table disagrees with {csv_path}")
    return sorted(
        results, key=lambda r: (r["arch"], r["family"], r["tp"], r["stride"], r["m"])
    )
