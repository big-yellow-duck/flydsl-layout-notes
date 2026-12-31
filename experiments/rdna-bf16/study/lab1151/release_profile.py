"""Associate captured GEMMs with actual rocprofv3 graph executions.

Count the kernel intervals in each ROCTx region. A union of other-queue
intervals overlapping the shared kernels is diagnostic. No profiler time
enters the independent HIP-event timing results.
"""

import argparse
import csv
import json
import re
from collections import Counter
from unittest.mock import patch

import model_report as model
from release_report import ARMS, BASE, validate

EXTRA = model.family.pattern.replace("shared_swiglu|", "shared_swiglu|shared_gate4|")
SYMBOLS = re.compile(EXTRA)


def merge(ranges):
    merged = []
    for start, end in sorted(ranges):
        assert start <= end
        if merged and merged[-1][1] >= start:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def span(items):
    return sum(end - start for start, end in items)


def overlap(a, b):
    i = j = 0
    shared = 0
    while i < len(a) and j < len(b):
        t, u = a[i]
        s, v = b[j]
        shared += max(0, min(u, v) - max(t, s))
        if u <= v:
            i += 1
        else:
            j += 1
    return shared


def intervals(path):
    marks = {
        r["Function"]: (int(r["Start_Timestamp"]), int(r["End_Timestamp"]))
        for r in model.events(path, "marker_api_trace")
        if r["Domain"] == "MARKER_CORE_RANGE_API"
    }
    assert len(merge(marks.values())) == len(marks)
    ids = model.graph_keys(path)
    banks = {k: [] for k in marks}
    for r in model.events(path, "kernel_trace"):
        t, u = int(r["Start_Timestamp"]), int(r["End_Timestamp"])
        owner = next((k for k, (lo, hi) in marks.items() if lo <= t < hi), None)
        if owner is None:
            continue
        graph = ids[int(r["Dispatch_Id"])]
        name = r["Kernel_Name"]
        assert "octave" not in name.lower()
        if graph:
            banks[owner].append(
                (t, u, name, r["Queue_Id"], int(r["Scratch_Size"]), graph)
            )
    return banks


def concurrent(bank, steps):
    shared = [
        (a, b, q)
        for a, b, name, q, _, _ in bank
        if name.startswith(("_shared_swiglu", "_shared_down", "_shared_gate4"))
    ]
    targets = merge((a, b) for a, b, _ in shared)
    queues = {q for _, _, q in shared}
    assert len(queues) <= 1, queues
    others = merge((a, b) for a, b, _, q, _, _ in bank if q not in queues)
    routed = merge(
        (a, b)
        for a, b, name, q, _, _ in bank
        if q not in queues
        and (
            "vllm::moe::topkGating" in name
            or name.startswith(("_dot_impl_", "_palette_impl_", "_direct_reduce_impl_"))
        )
    )
    dur = span(targets)
    active = overlap(targets, others)
    expert = overlap(targets, routed)
    assert 0 <= expert <= active <= dur
    return {
        "shared_union_us": round(dur / steps / 1000, 3),
        "other_queue_overlap_pct": round(100 * active / dur, 3) if dur else None,
        "routed_overlap_pct": round(100 * expert / dur, 3) if dur else None,
        "routed_symbols_us": round(span(routed) / steps / 1000, 3) if queues else None,
    }


def audit(tag):
    path = BASE / tag
    meta = json.loads((BASE / (tag + ".release.json")).read_bytes())
    validate(meta, trial=True)
    a = meta["options"]
    assert a["profile"] and a["rounds"] == 1
    full = a["mode"] == "full"
    steps = a["steps"] - a["warm"] if full else 1
    banks = intervals(path)
    with patch.object(model, "family", SYMBOLS):
        records = model.trace(path, measured_steps=steps)
    assert len(records) == len(banks) == len(ARMS) * len(meta["rows"])
    seen = set()
    result = []
    for r in records:
        label = r["tag"]
        bank = banks[label]
        prefix, arm, size = label.split("_")
        assert prefix == ("dual" if full else "pw") and arm in ARMS
        width = meta["rows"][size]
        state = meta["state"][arm]["ops"]
        expected = 1 if full else meta["audit"]["layouts"][str(width)][0]
        assert r["graph_calls"] == expected and r["new_outside"] == 0, r
        assert r["in_graph"] * steps == len(bank)
        assert 1 <= len(r["graph_ids"]) <= expected
        if full:
            assert len(r["graph_ids"]) == 1
        assert not (seen & set(r["graph_ids"]))
        seen.update(r["graph_ids"])
        families = Counter(r["graph_families"])
        count4 = families.pop("shared_gate4", 0)
        families["shared_swiglu"] += count4
        fixed = {**r, "graph_families": dict(families)}
        shared = model.shared_counts(fixed, state, width)
        hc, eager = model.hc_counts(r, state, width)
        assert not eager
        gdn, qsa = [
            count
            if any(k[:2] == [width, n] for k in state.get(role, {}).get("captured", []))
            else 0
            for role, n, count in [("gdn_pair", 12288, 30), ("qsa_pair", 9216, 10)]
        ]
        assert families["gdn_pair"] == (gdn + qsa) * steps, (label, families, gdn, qsa)
        matched = [
            (name, scratch) for _, _, name, _, scratch, _ in bank if SYMBOLS.match(name)
        ]
        assert len(matched) == steps * r["new_in_graph"]
        scratch = sum(v > 0 for _, v in matched)
        if arm in ("stock", "repeat"):
            assert not matched
        else:
            assert bool(matched) == any(
                any(row[0] == width for row in d["captured"]) for d in state.values()
            ), (label, state)
        row = {
            "arm": arm,
            "size": int(size),
            "width": width,
            "steps": steps,
            "graph_launches": r["graph_calls"],
            "graph_ids": r["graph_ids"],
            "all_in_graph": r["in_graph"],
            "custom_in_graph": r["new_in_graph"],
            "custom_outside_graph": r["new_outside"],
            "custom_scratch_calls": scratch,
            "gdn": gdn,
            "qsa": qsa,
            "hc": hc,
            "four_way": count4 // steps,
            **shared,
            **concurrent(bank, steps),
            "families": dict(r["graph_families"]),
        }
        result.append(row)
        print(
            label,
            expected,
            r["in_graph"],
            r["new_in_graph"],
            "scratch",
            scratch,
            "four way",
            count4 // steps,
            "overlap",
            row["other_queue_overlap_pct"],
        )
    return sorted(result, key=lambda r: (r["size"], ARMS.index(r["arm"])))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    rows = audit(a.tag)
    if a.write:
        with (BASE / a.tag / "audit.csv").open("x") as f:
            out = csv.DictWriter(f, fieldnames=list(rows[0]))
            out.writeheader()
            out.writerows(rows)
