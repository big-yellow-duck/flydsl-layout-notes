"""Check prefill experiments, setup costs and register controls on both cards."""

import argparse
import csv
import json
import math
import re
from collections import Counter
from functools import cache
from pathlib import Path
from statistics import median

from common import HERE, SHAPES, digest, paired
from compare import samples
from confirm import consistent
from finish_order import verify as check_order
from fixed_visit import ROTATION
from four_columns import schedules
from issue_budget import candidates
from lane_packets import description as packet_format
from lane_packets import validate as validate_packets
from large_rows import validate as check_rows
from lds_control import candidates as local_candidates
from locked_layout import RULES, compare, freeze
from paired_planes import check as check_vectors
from partial_reads import validate as check_partials
from records import materialize
from refill_trace import inspect as check_refills
from register_trace import inspect as check_registers
from static_offsets import validate as check_offsets
from tune import restore, rows

ROOT = Path(__file__).resolve().parent
REFERENCE = cache(samples)
STOPPED = {
    "spack-initial",
    "spack-ahead",
    "dotpairs-edge",
    "mults-edge",
    "sectors-edge",
    "ordered-edge",
}
REGISTER_STUDIES = {
    "pumped-isa": "pumped.py",
    "kpair-isa": "kpair.py",
    "rolling-isa": "rolling.py",
    "fourwide-isa": "fourwide.py",
    "transplant-isa": "vector_planes.py",
    "stride-isa": "stride.py",
    "partial-isa": "bound.py",
    "prefix-isa": "fold_inputs.py",
    "frames-isa": "fragments.py",
    "singlerow-isa": "fragments.py",
    "burst-isa": "run_packets.py",
    "immediate-isa": "static_planes.py",
    "temporal-isa": "temporal.py",
    "tempo2-isa": "temporal.py",
    "twinfinish-isa": "twin_commit.py",
    "gap-isa": "gap.py",
    "interior-isa": "arrivals.py",
}
REFILLS = {"refill-isa": "refilling.py", "recycled-isa": "recycle.py"}
BROAD = {"width-isa", "width-reference"}
LOCAL = {"local", "local-isa", "local-reference"} | BROAD
REGISTERS = {"budget", "budget-isa", "budget-reference"}


def trace(r, meta, name):
    model, m = r["model"], r["m"]
    assert m in {1 << j for j in range(14)}
    if "seed" not in r:
        assert name == "repeat"
        return
    h, i, e, k = SHAPES[model]
    offset = 0 if name == "order-control" else meta.get("offset", 0)
    sample = REFERENCE(model, m)
    assert r["seed"] == sample["seed"] + offset
    if "counts" not in r:
        assert name.endswith("-edge")
        return
    counts = r["counts"]
    assert len(counts) == e and sum(counts) == m * k and min(counts) >= 0
    if not offset:
        assert counts == sample["counts"]
    if "copies" in r:
        payload = sum(v > 0 for v in counts) * h * i * 27 // 16
        assert r["copies"] == max(1, math.ceil(meta.get("mib", 256) * 2**20 / payload))


def checks(node):
    if isinstance(node, list):
        yield from (x for child in node for x in checks(child))
    if not isinstance(node, dict):
        return
    if "relative_l2" in node:
        val = node["relative_l2"]
        assert (
            0 <= val < 0.002 and math.isfinite(node["max_abs"]) and node["max_abs"] >= 0
        )
        yield val
        return
    for child in node.values():
        yield from checks(child)


def stamps(stats, arrays, count):
    for x in arrays:
        assert len(x) == count and all(math.isfinite(t) and t > 0 for t in x)
        stats["series"] += 1
        stats["samples"] += count


def test(a, b):
    return {**paired(a, b), "both_halves": consistent(a, b)}


def layouts(r, h, stats):
    vals = r["us"]
    assert set(vals) == set(r["checks"])
    assert set(vals) - {"row"} == set(r["paired"])
    stamps(stats, vals.values(), h["rounds"])
    stamps(stats, r.get("prepare_us", {}).values(), h["rounds"])
    for name, old in (("paired", "row"), ("versus_panel", "pack")):
        for key, t in r.get(name, {}).items():
            assert t == test(vals[old], vals[key])


def placements(r, h, stats):
    assert len(r["locations"]) == 2
    if not h.get("no_panels"):
        assert tuple(map(tuple, r["layout"])) == RULES[r["model"]]
    win = True
    capture = True
    for part in r["locations"]:
        vals = part["us"]
        count = h["captures"]
        assert min(len(v) for v in part["checks"].values()) == count
        stamps(stats, vals.values(), h["rounds"] * count)
        expected = compare(vals["row"], vals["load"], count)
        assert part["paired"] == expected
        win &= expected["both_halves"]
        capture &= all(v["pass"] for v in expected["by_capture"])
        if r["m"] >= 256 and h["fresh"]:
            assert r["copies"] == 1
            times = part["fresh_us"]
            stamps(stats, times.values(), h["rounds"])
            assert part["fresh_paired"] == compare(times["row"], times["fresh"], 1)
            saving = expected["old_us"] - expected["new_us"]
            calls = int(median(times["convert"]) // saving) + 1 if saving > 0 else None
            assert part["break_even_calls"] == calls
    assert win == r["win"] and capture == r["capture_win"]


def runs(r, h, name, stats):
    entries = r["runs"]
    stats["skipped"] += len(r.get("skipped", []))
    if name.endswith("-edge"):
        if name == "fixedvisit-edge":
            for v in entries[1:]:
                for j in (0, 1):
                    assert not (v["plan"][j][6] ^ entries[1]["plan"][j][6]) & ROTATION
        for v in entries:
            if name == "ordered-edge":
                assert not (v["plan"][0][6] >> 244 & 3)
            if any("error" in t for t in v["checks"]):
                stats["rejected"] += 1
                if name in ("mults-edge", "sectors-edge"):
                    assert (r["model"], r["m"]) == ("Gemma4", 8192)
                    if name == "mults-edge":
                        assert (v["plan"][0][6] >> 244 & 15) in (1, 5, 9)
                    else:
                        assert v["plan"][0][6] & ROTATION == 8 << 39
                        assert entries[1]["plan"][0][6] ^ v["plan"][0][6] == 8 << 39
                    failed = v["checks"][-1]
                    assert failed["kind"] == 2 and failed["step"] == 2
                    assert "Mismatched elements: 13 / 23068672" in failed["error"]
            else:
                assert len(v["equal"]) == len(v["checks"]) == h["count"]
        return
    timed = [v for v in entries if "us" in v]
    for v in entries:
        if "us" not in v:
            assert "failure" in v["check"]
            stats["rejected"] += 1
    count = 2 if name == "order-control" else h.get("captures", 1)
    stamps(stats, (v["us"] for v in timed), count * h["rounds"])
    if "skew" in r:
        by_plan = {restore(v["plan"]): v["us"] for v in timed}
        by_label = {k: by_plan[restore(plan)] for k, plan in r["variants"].items()}
        for key, values in r["skew"].items():
            assert len(values) == h["count"]
            assert r["paired"][key] == test(by_label["tile"], by_label[key])
            if key != "tile":
                assert all(
                    v[k] == 0
                    for v in values
                    for k in ("mid", "mid8", "output", "parts", "sm")
                )
    elif name.endswith("-check"):
        (base,) = [v for v in timed if v["kind"] == "current"]
        for v in timed:
            if v is base:
                continue
            a, b = base["us"], v["us"]
            parts = [paired(a[j::count], b[j::count]) for j in range(count)]
            good = consistent(a, b) and all(t["pass"] for t in parts)
            assert v["paired"] == {
                **paired(a, b),
                "by_capture": parts,
                "confirmed": good,
            }
            stats["confirmed"] += good
            if name in ("twinfinish-check", "gap-check"):
                from check_stages import unsplit

                plan = restore(v["plan"])
                assert ("single_control" in v) == (unsplit(plan) != plan)
                if "single_control" in v:
                    (single,) = [
                        t["us"] for t in timed if restore(t["plan"]) == unsplit(plan)
                    ]
                    assert v["single_control"] == {
                        **test(single, b),
                        "by_capture": [
                            paired(single[j::count], b[j::count]) for j in range(count)
                        ],
                    }
            if "schedule_control" in v:
                (control,) = [
                    t["us"]
                    for t in timed
                    if t["kind"] == "schedule" and t["plan"][3] == v["plan"][3]
                ]
                assert v["schedule_control"] == test(control, b)
    elif name == "packets-layer":
        assert h["mib"] == 256 and timed[0]["kind"] == "raw"
        by_plan = {restore(v["plan"]): v["us"] for v in timed}
        assert len(by_plan) == len(timed)
        for v in timed[1:]:
            assert v["paired"] == test(timed[0]["us"], v["us"])
            plan = restore(v["plan"])
            prepared = [packet_format(t) for t in plan[:2]]
            if not any(prepared):
                assert v["kind"] == "original" and "same_tile" not in v
                continue
            assert v["kind"] == "prepared" and sum(map(bool, prepared)) == 1
            ordinary = [(*t[:6], t[6] & ~(255 << 128)) for t in plan[:2]]
            control = by_plan.get((*ordinary, *plan[2:]))
            assert ("same_tile" in v) == (control is not None)
            if control is not None:
                assert v["same_tile"] == test(control, v["us"])
    elif any("paired" in t for t in timed):
        assert timed[0]["kind"] == "raw"
        for v in timed:
            assert v["paired"] == test(timed[0]["us"], v["us"])


def analyze(name, path, hashes, strict=True):
    data = rows(path)
    h = next(data)
    for sha in re.findall(r'"([0-9a-f]{64})"', json.dumps(h)):
        assert sha in hashes, (name, sha)
    stats = Counter()
    seen = set()
    worst = 0.0
    offline = name.endswith("-isa")
    if offline:
        assert "device" not in h
    else:
        target = (
            ("1", 114)
            if name
            in (
                "budget-reference",
                "local-reference",
                "width-reference",
                "packet-retest",
                "panel-reference",
            )
            else ("0", 84)
        )
        assert (h["device"]["rocr"], h["device"]["pci_bus"]) == target
        assert h["device"]["arch"].startswith("gfx1201")
    for r in data:
        stats["records"] += 1
        if name in REGISTERS or name in LOCAL:
            cfg = tuple(r["config"])
            assert cfg not in seen
            seen.add(cfg)
            if offline and name in LOCAL:
                bands = cfg[0] // 16
                width = 4 if name in BROAD else 2
                step = width * 4 * bands
                assert h["steps"] % step == 0 and r["wmma"] and r["wmma"] % step == 0
                assert r["vector_reads"] * step == 2 * (bands + width) * r["wmma"]
                assert r["dual_ops"] == 8 * r["wmma"]
                assert not r["spill"] and not r["scratch"]
            elif offline:
                _, width, slots, style, _ = cfg
                assert r["wmma"] >= width and r["wmma"] % width == 0
                assert (
                    r["dual_ops"] + r["single_ops"] == (8 if slots else 0) * r["wmma"]
                )
                assert not (r["dual_ops"] if style == 4 else r["single_ops"])
                assert not r["spill"] and not r["scratch"]
            else:
                assert r["exact_draws"] == 2
                stats["checks"] += r["exact_draws"]
                stamps(stats, [r["us"]], h["rounds"])
                assert (
                    r["tflops"]
                    == 8192 * h["steps"] * h["waves"] / median(r["us"]) * 1e-6
                )
            continue
        if offline:
            if name == "gap-isa" and r["kind"] == "_launch_commit_impl":
                from barrier_paths import audit

                if r["tile"][0][6] >> 162 & 7:
                    assert audit(r["control_flow"]) == r["barriers"]
            stats["spills"] += bool(r["spill"] or r["scratch"])
            if "wmma" in r:
                assert r["wmma"] + r.get("dot4", 0) > 0
            continue
        packet = name == "packet-retest"
        key = (r["model"], r["m"], r.get("offset" if packet else "changed"))
        assert key not in seen, (key, name)
        seen.add(key)
        trace(r, dict(h, offset=r["offset"]) if packet else h, name)
        errors = list(checks(r))
        assert errors
        worst = max(worst, max(errors))
        stats["checks"] += len(errors)
        if packet:
            import packet_retest

            packet_retest.verify(r, h)
            for item in r["locations"]:
                stamps(stats, item["us"].values(), h["rounds"] * h["captures"])
        elif "locations" in r:
            assert bool(h.get("same_code")) == (name == "isolated")
            if h.get("same_code"):
                assert h["code"] == 5 and not h["no_panels"] and not h["fresh"]
            placements(r, h, stats)
        elif "us" in r:
            layouts(r, h, stats)
        elif "runs" in r:
            runs(r, h, name, stats)
        else:
            assert name == "repeat" and len(r["replays"]) == h["count"]
    if strict:
        if name == "mults-edge":
            assert stats["rejected"] == 15 and stats["records"] == 19
        if name == "sectors-edge":
            assert stats["rejected"] == 1 and stats["records"] == 19
        if name == "fixedvisit-edge":
            assert not stats["rejected"] and stats["records"] == 19
        if name == "ordered-edge":
            # Only the six completed cases reached disk. The initial
            # control failed before the Qwen3 M=8192 case could be appended.
            assert stats["records"] == 6 and h["offset"] == 2819
        if name == "packet-retest":
            assert seen == {("Qwen3.8", 2048, offset) for offset in (0, 2111)}
        if name in {"packets-edge", "packets-layer"}:
            assert {(k[0], k[1]) for k in seen} == {
                (model, m) for model in SHAPES for m in (1024, 2048, 4096, 8192)
            }
            validate_packets()
        if name in BROAD:
            pairs = {(a, b) for _, a, b, _ in local_candidates()}
            assert seen == {
                (gm, a, b, mode)
                for gm in (32, 48, 64)
                for a, b in pairs
                for mode in schedules(gm)
            }
        elif name in LOCAL:
            assert seen == set(local_candidates())
        if name in REGISTERS:
            assert seen == set(candidates())
        if "kernels" in h:
            assert h["kernels"] == stats["records"]
        if name in {
            "locked",
            "panel-reference",
            "contiguous",
            "prepared",
            "isolated",
            "bytes",
            "spack",
            "r3k32",
            "bitpack",
            "lanes",
            "lanes-cross",
        }:
            assert {(k[0], k[1]) for k in seen} == {
                (m, n) for m in h["models"] for n in h["ms"]
            }
    return {
        "study": name,
        "status": "stopped"
        if name in STOPPED
        else "offline"
        if offline
        else "measured",
        **{
            k: stats[k]
            for k in (
                "records",
                "series",
                "samples",
                "checks",
                "confirmed",
                "rejected",
                "skipped",
                "spills",
            )
        },
        "max_relative_l2": f"{worst:.8g}",
        "source": hashes[h["source"]],
        "sha256": digest(path),
    }


def sources(main, extra, paths, tree):
    hashes = {}
    for folder in [HERE, extra, tree]:
        for p in folder.rglob("*.py"):
            hashes.setdefault(digest(p), p.name)
    for p in [*main.values(), *paths.values()]:
        hashes[digest(p)] = p.name
    for p in [
        extra / "border-verified.jsonl",
        tree / "observations/border-verified.jsonl",
        extra / "panel-table.jsonl",
        tree / "observations/panel-table.jsonl",
    ]:
        if p.exists():
            hashes[digest(p)] = p.name
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path)
    parser.add_argument("--write", type=Path)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    with (
        materialize() as (baselines, _),
        materialize(ROOT / "results") as (paths, tree),
    ):
        freeze(paths["fixed"])
        sha = sources(baselines, args.sources or tree, paths, tree)
        result = []
        for k, path in sorted(paths.items()):
            if args.only and k not in args.only:
                continue
            try:
                record = analyze(k, path, sha, not args.partial)
                if k == "panel-reference":
                    assert next(rows(path))["training"] == digest(paths["fixed"])
                    cached = (
                        args.sources if args.sources else tree / "observations"
                    ) / "panel-table.jsonl"
                    data = rows(path)
                    head = next(data)
                    assert head["base"] == digest(cached)
                    assert head["preserve_overlap"] and head["fresh"]
                    assert head["code"] == 0 and head["offset"] > 0
                    plans = {
                        (r["model"], r["m"]): r["selector"]
                        for r in rows(cached)
                        if "selector" in r
                    }
                    for r in data:
                        assert plans[r["model"], r["m"]] == r["plan"]
                record["register_schedules"] = ""
                if k in REGISTER_STUDIES and not args.partial:
                    source = (args.sources or tree / "prototypes") / REGISTER_STUDIES[k]
                    record["register_schedules"] = check_registers(source, path)
                if k in REFILLS and not args.partial:
                    source = (args.sources or tree / "prototypes") / REFILLS[k]
                    record["register_schedules"] = check_refills(source, path)
                record["descriptor_grids"] = ""
                if k in ("sectors-isa", "fixedvisit-isa") and not args.partial:
                    source = (args.sources or tree / "prototypes") / "sectors.py"
                    record["descriptor_grids"] = check_order(source)
                record["vector_addresses"] = ""
                if k in ("adjacent-isa", "frames-isa") and not args.partial:
                    file = "vector_planes.py" if k == "adjacent-isa" else "fragments.py"
                    source = (args.sources or tree / "prototypes") / file
                    record["vector_addresses"] = check_vectors(source)
                if k == "immediate-isa" and not args.partial:
                    record["vector_addresses"] = check_offsets()
                record["row_partitions"] = ""
                if k == "unequal-isa" and not args.partial:
                    record["row_partitions"] = check_rows()
                if k in ("partial-isa", "frames-isa") and not args.partial:
                    record["row_partitions"] = check_partials()
                if k == "burst-isa" and not args.partial:
                    from weight_runs import validate

                    record["vector_addresses"] = validate()
                result.append(record)
            except Exception:
                print("Failed", k)
                raise
        if args.write:
            assert not args.partial and not args.only
            with args.write.open("w", newline="") as f:
                writer = csv.DictWriter(
                    f, fieldnames=result[0].keys(), lineterminator="\n"
                )
                writer.writeheader()
                writer.writerows(result)
        print(
            len(result),
            "studies",
            sum(v["series"] for v in result),
            "timing series",
            sum(v["checks"] for v in result),
            "comparisons with reference",
        )


if __name__ == "__main__":
    main()
