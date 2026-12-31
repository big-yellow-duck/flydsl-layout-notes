"""Audit 80-weight rotations and the separately collected counter replays."""

import argparse
import csv
import json
from math import ceil
from statistics import median

from hc_gated.dot_lab.subwave_audit import decode
from hc_gated.dot_lab.subwave_report import gain
from lab1151.sequence_report import report
from lab1151.summarize_pmc import profile_samples

from .grid import ROOT, read, records, route, save

PRIVATE = ("fold_down", "strip_down", "asym_down", "visit_strip")


def family(s):
    return s if isinstance(s, str) else s["kernel"]


def load(tag):
    rows = {}
    for n, line in enumerate((ROOT / (tag + ".jsonl")).read_text().splitlines()):
        rec = json.loads(line)
        key = rec["key"]
        assert rec["n"] == n and key == route(rec["m"]) and key not in rows
        assert rec["specs"][0] == "stock" and len(rec["specs"]) == len(rec["errors"])
        assert all(len(e) == 4 and 0 <= min(e) <= max(e) < 0.006 for e in rec["errors"])
        if rec["copies"] > 1:
            assert set(rec["times"]) == {"rotate"}
            samples = rec["times"]["rotate"]
            assert len(samples) == len(rec["specs"])
            assert all(sorted(x) == list(range(len(samples))) for x in rec["orders"])
            assert all(
                len(v) == len(rec["orders"]) and all(0 < x < 1e6 for x in v)
                for v in samples
            )
        rows[key] = rec
    assert rows and all(
        len({r[k] for r in rows.values()}) == 1 for k in ("seed", "reverse", "source")
    )
    return rows


def screen(tag, plan):
    table = read(plan)
    trial = {}
    data = load(tag)
    assert set(table) == set(data)
    out = []
    for key, r in data.items():
        m = r["m"]
        methods = r["specs"]
        assert methods == ["stock", "stock", *table[key]]
        assert r["copies"] == (80 if m <= 8 else 16)
        assert len(r["orders"]) == 12
        for j in range(1, 11, 2):
            assert r["orders"][j] == r["orders"][j + 1][::-1]
        s = r["times"]["rotate"]
        clean = [i for i in range(2, len(s)) if r["errors"][i][0] < 0.003]
        base = [0, 1]
        candidates = clean
        if m > 8 and tag != "overlap":
            base.extend(i for i in clean if family(methods[i]) not in PRIVATE)
            candidates = [i for i in clean if family(methods[i]) in PRIVATE]
        returns = min(base, key=lambda i: median(s[i]))
        if tag == "decode":
            assert methods[2] == read("read_installed")[key] and 2 in clean
            candidates = [i for i in clean if i != 2]
            returns = 2
        if tag in ("decode", "refine", "overlap"):
            assert r["clock"] == "hip_event"
        score = [min(gain(s, i, j) for j in {0, 1, returns}) for i in range(len(s))]
        winner = max(candidates, key=score.__getitem__)
        trial[key] = {"current": methods[returns], "candidate": methods[winner]}
        print(
            m,
            family(methods[returns]),
            family(methods[winner]),
            round(median(s[0]), 3),
            round(median(s[returns]), 3),
            round(median(s[winner]), 3),
            round(score[winner], 2),
        )
        for i, spec in enumerate(methods):
            out.append(
                {
                    "m": m,
                    "copies": r["copies"],
                    "slot": i,
                    "family": family(spec),
                    "us": median(s[i]),
                    "stock_us": median(s[0]),
                    "repeat_us": median(s[1]),
                    "current_us": median(s[returns]),
                    "saved_pct": score[i],
                    "winner": i == winner,
                    "max_rel_fp": r["errors"][i][0],
                    "max_rel_capture": r["errors"][i][2],
                    "rel_inject": r["errors"][i][3],
                    "stock_different": r["stock_different"],
                    "spec": json.dumps(spec, sort_keys=True),
                }
            )
    save(tag + "_hold", trial)
    records(tag + "_screen", out)
    if max(r["m"] for r in out) <= 8:
        save(tag + "_trial", {k: [p["candidate"]] for k, p in trial.items()})
        selections = {}
        for key, data_row in data.items():
            chosen = sorted(
                (
                    r
                    for r in out
                    if r["m"] == data_row["m"]
                    and r["family"] != "stock"
                    and r["saved_pct"] > 2
                    and r["max_rel_fp"] < 0.003
                ),
                key=lambda r: -r["saved_pct"],
            )
            if chosen:
                selections[key] = [json.loads(r["spec"]) for r in chosen]
        save(tag + "_alternates", selections)


def verify(tag):
    held = read(tag + "_hold")
    a, b = (load(tag + "_" + s) for s in ("a", "b"))
    assert list(a) == list(reversed(b)) and set(a) == set(held)
    out = []
    passes = {}
    labels = ("stock", "current", "repeat", "worker")
    for key, case in held.items():
        p, q = a[key], b[key]
        clock = p.get("clock", "graph_sync")
        assert clock == q.get("clock", "graph_sync")
        if tag.startswith(
            ("width", "short", "gpu_", "refine", "overlap", "decode", "visit")
        ):
            assert clock == "hip_event"
        assert (
            p["seed"] != q["seed"]
            and p["reverse"] != q["reverse"]
            and p["source"] == q["source"]
        )
        assert (
            p["specs"]
            == q["specs"]
            == ["stock", case["current"], case["current"], case["candidate"]]
        )
        assert p["copies"] == q["copies"] == 80
        assert len(p["orders"]) == len(q["orders"]) == 24
        pair = [
            {
                "seed": r["seed"],
                "order": [[labels[i] for i in order] for order in r["orders"]],
            }
            for r in (p, q)
        ]
        times = [dict(zip(labels, r["times"]["rotate"], strict=True)) for r in (p, q)]
        errors = [max(r["errors"][3][i] for r in (p, q)) for i in range(4)]
        entry = {
            "key": key,
            "m": p["m"],
            "current": family(case["current"]),
            "candidate": family(case["candidate"]),
            "max_fp32": errors[0],
            "max_stock": errors[1],
            "max_capture": errors[2],
            "rel_inject": errors[3],
        }
        result = report(
            pair, entry, times, [("stock", "stock"), ("current", "current", "repeat")]
        )
        threshold = max(2.0, 2 * result["current_max_aa_drift_pct"])
        passed = errors[0] < 0.003 and all(
            result[ref + "_min_saved_pct"] > threshold
            and result[ref + "_weaker_order_pct"] > 0
            and result[ref + "_min_wins"] >= 18
            for ref in ("stock", "current")
        )
        if clock == "hip_event":
            result["clock"] = clock
        result.update(threshold_pct=threshold, passed=passed)
        out.append(result)
        if passed:
            passes[key] = [case["candidate"]]
        print(
            p["m"],
            result["candidate"],
            round(result["stock_saved_pct"], 2),
            round(result["current_min_saved_pct"], 2),
            passed,
        )
    records(tag + "_held", out)
    save(tag + "_pass", passes)


def metadata():
    rows = []
    for name in (
        *PRIVATE,
        "strip_down_256",
        "width_strip",
        "short_strip",
        "refine_fold_down",
        "refine_asym_down",
    ):
        path = ROOT / (name + "_isa.csv")
        if not path.is_file():
            continue
        with path.open() as f:
            for rec in csv.DictReader(f):
                if name == "width_strip" and int(rec["m"]) in (256, 512, 1024):
                    assert any(
                        row["digest"] == rec["digest"] and row["m"] == rec["m"]
                        for row in rows
                    )
                    continue
                rows.append(rec)
    for table in ("traffic_paths.csv", "strip_paths.csv", "visit_paths.csv"):
        trace = ROOT / table
        if not trace.is_file():
            continue
        with trace.open() as f:
            traced = {r["digest"]: r["expected_issue"] for r in csv.DictReader(f)}
        for r in rows:
            if r["digest"] in traced:
                assert (
                    r.get("expected_issue", traced[r["digest"]]) == traced[r["digest"]]
                )
                r["expected_issue"] = traced[r["digest"]]
    return rows


def low_metadata(m, s):
    """Each packed B row occupies 32 wave-level 128-bit reads."""
    possible = []
    for name in ("prior_isa", "extra_isa", "decode_isa"):
        src = ROOT / (name + ".csv")
        if not src.is_file():
            continue
        with src.open() as f:
            possible.extend(
                v
                for v in csv.DictReader(f)
                if v["key"] == route(m) and json.loads(v["spec"]) == s
            )
    (isa,) = possible
    waves = s["waves"]
    j = s.get("cols", 1)
    l = s.get("lanes", 32)
    rows = s.get("rows", m)
    cols = j * (32 // l)
    groups = 272 * (m // rows) // cols
    stores = groups * rows
    kind = s["kernel"]
    if kind == "dot":
        assert groups % waves == 0
        groups //= waves
        stores = groups * waves * m * (1 if s["packed"] else j)
    elif kind == "row_dot" and waves > 1:
        width = 1 << (waves - 1).bit_length()
        stores = groups * ((m * cols * width + 31) // 32)
    loads = 272 * (m // rows) * 32 * (j + rows) // j
    trace = ROOT / "low_paths.csv"
    if trace.is_file():
        with trace.open() as f:
            for r in csv.DictReader(f):
                if isa["digest"] == r["digest"]:
                    isa["expected_issue"] = r["expected_issue"]
                    assert loads == int(r["loads"]) and stores == int(r["stores"])
    if isa["table"] == "low_extra_raw.json":
        assert int(isa["loads"]) * groups * waves == loads
    isa.update(
        wave_count=groups * waves,
        block_size=waves * 32,
        expected_loads=loads,
        expected_stores=stores,
        spills=max(
            int(isa[k])
            for k in (
                "scratch",
                "private_segment_fixed_size",
                "vgpr_spill_count",
                "sgpr_spill_count",
            )
        ),
    )
    return isa


def high_metadata(m, s):
    """Control projections use masked stores on the final N tile.

    Full buffer reads still issue for a discarded out-of-range vector.
    Split-K stages have a distinct launch for the FP32 reduction.
    """
    rows = []
    for name in ("prior_isa", "width_prior_isa", "short_isa", "overlap_isa"):
        path = ROOT / (name + ".csv")
        if not path.is_file():
            continue
        with path.open() as f:
            rows = [
                r
                for r in csv.DictReader(f)
                if r["key"] == route(m) and json.loads(r["spec"]) == s
            ]
        if rows:
            break
    bm, bn = s["group_tile_m"], s["group_tile_n"]
    assert not s.get("direct", 0)
    groups = ceil(m / bm) * ceil(272 / bn)
    parts = s.get("parts", 1)
    wk = s.get("waves_k")
    waves = wk or s["waves_m"] * s["waves_n"]
    loads = groups * (bm + bn) * (64 if wk else 32)
    assert len(rows) == 1 + int(parts > 1)
    rows[0].update(
        wave_count=groups * waves * parts, block_size=32 * waves, expected_loads=loads
    )
    if parts > 1:
        width = s.get("reduction_width", 4)
        block = s.get("reduction_threads", 128)
        assert m * 272 % (width * block) == 0
        count = m * 272 // width // 32
        rows[1].update(
            wave_count=count,
            block_size=block,
            expected_loads=count * parts,
            expected_stores=count,
        )
    for i, r in enumerate(rows):
        assert i == int(r["part"])
        r["spills"] = max(
            int(r[k])
            for k in (
                "scratch",
                "private_segment_fixed_size",
                "vgpr_spill_count",
                "sgpr_spill_count",
            )
        )
    return rows


def manifests(m, s, info):
    if m <= 8:
        return [low_metadata(m, s)]
    if family(s) not in PRIVATE:
        return high_metadata(m, s)
    (isa,) = [
        v
        for v in info
        if int(v["m"]) == m and all(v.get(k) == str(value) for k, value in s.items())
    ]
    return [isa]


def check_dispatch(spec, call, isa):
    assert int(isa["spills"]) == 0
    if family(spec) in PRIVATE:
        assert call["symbol"].startswith("_hc_down")
    assert call["Grid_Size"] == int(isa["wave_count"]) * 32 and call[
        "Workgroup_Size"
    ] == int(isa["block_size"])
    # The hardware descriptor allocates LDS in 512-byte blocks. LLVM's
    # object note is byte-exact, while the profiler shows the reservation.
    required = int(isa["group_segment_fixed_size"])
    allocated = ((required + 511) // 512) * 512
    assert call["LDS_Block_Size"] == allocated and not call["Scratch_Size"]
    assert call["VGPR_Count"] >= int(isa["vgpr_count"])
    expected = {
        "wave_count": "SQ_WAVES_sum",
        "expected_issue": "SQ_INSTS_ALL_sum",
        "expected_stores": "SQ_INSTS_TEX_STORE_sum",
        "expected_loads": "SQ_INSTS_TEX_LOAD_sum",
    }
    for k, counter in expected.items():
        if k in isa:
            assert call[counter] == int(isa[k]), (spec, counter, call[counter], isa[k])


def profile(tag):
    cases = load(tag)
    raw, bad, batches = profile_samples(ROOT / tag, decode, complete=True)
    assert not bad and set(batches) == {
        (n, j) for n in range(len(cases)) for j in range(4)
    }
    info = metadata()
    out = []
    for n, r in enumerate(cases.values()):
        assert r["copies"] == 1 and len(r["specs"]) == 4
        for i, spec in enumerate(r["specs"]):
            runs = batches[n, i]
            assert set(runs) == set(range(5))
            row = {
                "m": r["m"],
                "slot": i,
                "family": family(spec),
                "dispatches": len(runs[0]),
                "symbols": " / ".join(d["symbol"] for d in runs[0]),
                "digest": "",
                "expected_loads": "",
                "expected_issue": "",
                "lds_required": "",
                "lds_allocated": " / ".join(str(d["LDS_Block_Size"]) for d in runs[0]),
                "vgpr_allocated": " / ".join(str(d["VGPR_Count"]) for d in runs[0]),
                "spec": json.dumps(spec, sort_keys=True),
            }
            for name in runs[0][0]:
                if name.startswith("SQ_") or name == "FETCH_SIZE":
                    row[name] = median(
                        sum(t[name] for t in calls) for calls in runs.values()
                    )
            if family(spec) != "stock":
                desc = manifests(r["m"], spec, info)
                row.update(
                    digest=" / ".join(v["digest"] for v in desc),
                    lds_required=" / ".join(
                        v["group_segment_fixed_size"] for v in desc
                    ),
                    expected_loads=sum(int(v["expected_loads"]) for v in desc),
                    expected_issue=desc[0].get("expected_issue", ""),
                )
                for calls in runs.values():
                    for call, isa in zip(calls, desc, strict=True):
                        check_dispatch(spec, call, isa)
            out.append(row)
    records(tag + "_summary", out)
    print(len(raw), "dispatches", len(out), "cases")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("--screen")
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    if args.screen:
        screen(args.tag, args.screen)
    elif args.audit:
        profile(args.tag)
    else:
        verify(args.tag)
