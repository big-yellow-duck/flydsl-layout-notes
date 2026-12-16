"""Validate the BF16 activation dispatch and regenerate the layer comparison."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
from statistics import geometric_mean, median

from catalog import HERE, PROJECTIONS, TOKENS
from report import RAW, analyze
from report import variant as wmma_variant
from tuning import OUTPUT as WMMA

VERSIONS = ("0.4.1", "0.5.5")
PATH_REPORTS = (
    "decode",
    "eight",
    "retile",
    "scales",
    "tiles",
    "geometry",
    "narrow",
    "striped",
    "panels",
    "streaming",
    "counters",
    "pairs",
    "overlap",
    "vectors",
    "chunks",
    "reciprocal",
    "interleave",
    "kva",
    "ba",
    "grid",
    "rowwaves",
    "midrows",
    "mixed",
)


def includes(report, first):
    """Check whether a report includes a change introduced in an earlier run."""
    return report in PATH_REPORTS[PATH_REPORTS.index(first) :]


def collect(folder, backend):
    def lines(pattern):
        return [
            json.loads(line)
            for path in sorted(folder.glob(pattern))
            for line in path.read_text().splitlines()
        ]

    return {
        "rows": lines("pair-*.jsonl"),
        "prepared": lines("prepared-*.jsonl"),
        "isa": lines("activation.jsonl"),
        "wmma_isa": lines("audit-*.jsonl"),
        "overlap": lines("overlap.jsonl"),
        "sha256": {
            name: hashlib.sha256((backend / name).read_bytes()).hexdigest()
            for name in (
                "rdna4/config.py",
                "rdna4/activation.py",
                "rdna4/wmma.py",
                "rdna4_flydsl.py",
            )
        },
    }


def coords(r):
    return r["m"], r["n"], r["k"]


def variant(r):
    return (
        r["n"] if r["columns"] else 0,
        r["k"],
        r["width"],
        r["columns"],
        r.get("stream_input", False),
        r.get("clears", False),
        r.get("paired", False),
    )


def summarize(version, run, base, tuned, name, middle):
    isa = {variant(r): r for r in run["isa"]}
    assert len(isa) == len(run["isa"])
    assert {variant(r) for r in run["rows"]} == set(isa)
    wmma = run.get("wmma_isa", [])
    if middle == "previous":
        assert len(wmma) == len({wmma_variant(r) for r in wmma})
        assert {wmma_variant(r) for r in wmma} == {wmma_variant(r) for r in run["rows"]}
    extra = []
    if includes(name, "overlap"):
        (mixed,) = run["overlap"]
        extra.append(mixed["isa"])
        if name == "mixed":
            extra.extend([mixed["tall_isa"], mixed["short_isa"]])
        checks = mixed["checks"]
        if includes(name, "chunks"):
            assert len(checks) == 104 and len({r["m"] for r in checks}) == 52
            for check in checks:
                rows = check["split"]
                assert bool(rows) == (check["m"] >= 1696)
                if rows:
                    assert sum(rows) == check["m"] and max(rows) < 4352
        else:
            assert len(checks) == 34
        assert len(checks) == 2 * len({r["m"] for r in checks})
        assert max(r["relative_l2"] for r in checks) < 0.005
    assert all(
        not any(
            r[k]
            for k in (
                "vgpr_spill_count",
                "sgpr_spill_count",
                "private_segment_fixed_size",
                "scratch_ops",
            )
        )
        for r in [*isa.values(), *wmma, *extra]
    )
    samples = {coords(r): r for r in run["rows"]}
    controls = {coords(r): r for r in tuned["rows"]}
    has_probe = name == "retile" or (name == "streaming" and bool(run.get("prepared")))
    if has_probe:
        prepared = {coords(r): r for r in run["prepared"]}
        assert len(prepared) == len(run["prepared"])
        assert set(prepared) == {
            key
            for key, item in samples.items()
            if key[0] in (32, 64, 128) and not item["columns"]
        }
    assert len(samples) == len(run["rows"]) == len(base)
    rows = []
    for ref in base:
        key = coords(ref)
        r = samples[key]
        assert r["shard"] == ref["shard"]
        control = controls[key]
        if name == "geometry":
            if variant(r) != variant(control):
                assert r["config"] == control["config"] and r["columns"] == 64
        elif name == "retile":
            assert variant(r) == variant(control)
        elif name == "streaming":
            assert (r["width"], r["columns"]) == (control["width"], control["columns"])
            assert r["relative_l2"]["after"] == r["relative_l2"]["previous"]
            assert r["config"] == dict(
                control["config"],
                right_cache_modifier=r["config"]["right_cache_modifier"],
            )
        elif name == "counters":
            changed_tile = key in ((64, 5120, 2048), (64, 7168, 5120))
            assert (r["config"] != control["config"]) == changed_tile
            if not changed_tile:
                assert r["relative_l2"]["after"] == r["relative_l2"]["previous"]
            elif key[2] == 2048:
                assert r["config"]["split_k"] == 2
            else:
                assert r["config"]["workgroup_split_k"] == 2
        elif name == "midrows":
            # The catalog jumps from 32 to 64 tokens. These 19 projections
            # at 64 rows also keep their previous wave grids.
            changed = False
            assert control["config"] == r["config"]
        elif name == "rowwaves":
            changed = key == (64, 7168, 5120)
            assert (control["config"] != r["config"]) == changed
            if changed:
                cfg = r["config"]
                assert cfg["workgroup_split_k"] == 2 and cfg["split_k"] == 1
                assert cfg["group_tile_n"] == 32 and cfg["stage_k"] == 64
                assert cfg["waves_per_group_m"] == cfg["lds_buffers"] == 2
        elif name == "kva":
            changed = key[1:] == (576, 7168) and key[0] in (256, 512, 1024)
            assert (control["config"] != r["config"]) == changed
            if changed:
                cfg = r["config"]
                assert cfg["split_k"] == 1 and cfg["group_tile_n"] == 32
                assert cfg["workgroup_split_k"] == (4 if key[0] <= 512 else 2)
        elif name != "refined":
            assert r["config"] == control["config"]
        m, n, k = key
        assert max(r["relative_l2"].values()) < 0.005
        assert r["rotation"] * n * k * 9 // 16 >= 128 * 2**20
        row = {
            "flydsl": version,
            "projection": ref["projection"],
            "m": m,
            "n": n,
            "k": k,
            "width": r["width"],
            "columns": r["columns"],
            "activation_vgprs": isa[variant(r)]["vgpr_count"],
            "relative_l2": r["relative_l2"]["after"],
        }
        if name == "refined":
            row["retiled"] = r["config"] != control["config"]
        elif name in PATH_REPORTS:
            if r["width"] > 16 and r["columns"] in (16, 32, 48, 64, 96):
                assert n % 16 == 0
                if includes(name, "ba") and n == 96 and m <= 80:
                    assert k == 5120 and r["columns"] == 16
                    assert 11 <= m <= 80 and r["width"] == (64 if m <= 40 else 160)
                elif includes(name, "panels") and n == 96 and m > 16:
                    assert k == 5120 and r["width"] == 128
                    assert (m, r["columns"]) in (
                        (64, 32),
                        (128, 32),
                        (256, 48),
                        (512, 96),
                        (4096, 96),
                        (8192, 96),
                    )
                elif includes(name, "panels") and n == 576 and m > 8:
                    assert k == 7168 and 9 <= m <= 16
                    assert (r["width"], r["columns"]) == (128, 32)
                elif n < 1024:
                    assert includes(name, "narrow")
                    if n == 96:
                        assert (
                            k == 5120
                            and 11 <= m <= 16
                            and (r["width"], r["columns"]) == (80, 16)
                        )
                    else:
                        assert (n, k) == (576, 7168)
                        assert 4 <= m <= 8 and (r["width"], r["columns"]) == (112, 16)
                elif r["columns"] == 64:
                    assert includes(name, "geometry") and 3 <= m <= 16 and n % 64 == 0
                    assert k == 2048 and r["width"] == 128
                elif r["columns"] == 32:
                    assert includes(name, "tiles") and 9 <= m <= 16 and n % 32 == 0
                    assert (k, r["width"]) in ((3072, 128), (3840, 96), (4096, 128))
                elif k == 2048:
                    assert 4 <= m <= 16 and r["width"] == 128
                else:
                    assert includes(name, "eight") and 3 <= m <= 8
                    assert k % (4 * r["width"]) == 0
                    assert 8 <= k // (4 * r["width"]) <= 16
                row["path"] = "Fused WMMA"
            elif r["columns"]:
                assert r["width"] == 16 and k % 256 == 0
                row["path"] = "Fused dot"
            else:
                assert k % (32 * r["width"]) == 0
                row["path"] = "Conversion + WMMA"
            row["previous_width"] = control["width"]
            row["previous_columns"] = control["columns"]
            row["changed"] = variant(r) != variant(control)
            if name in ("retile", "geometry") and r["config"] != control["config"]:
                assert not r["columns"]
                row["changed"] = True
            if includes(name, "overlap"):
                if name == "ba":
                    changed = (n == 96 and m in (9, 12, 13, 16, 32, 64, 256)) or (
                        n == 576 and m == 3
                    )
                    assert (variant(r) != variant(control)) == (
                        n == 96 and m in (12, 13, 16, 32, 64)
                    )
                else:
                    assert variant(r) == variant(control)
                if not (
                    (name == "ba" and changed and m != 256)
                    or (name == "interleave" and r["interleaved"])
                    or (name == "kva" and changed and m <= 512)
                ):
                    assert r["relative_l2"]["after"] == r["relative_l2"]["previous"]
                if includes(name, "chunks"):
                    expected = {
                        2048: [1152, 896],
                        4096: [1024, 3072],
                        8192: [1024, 3072, 4096],
                    }
                    if includes(name, "grid"):
                        expected[8192] = [1024, 1792, 1792, 1792, 1792]
                    if name == "mixed":
                        expected = {
                            2048: [768, 1280],
                            4096: [1024, 1792, 1280],
                            8192: [1536, 1792, 1792, 1792, 1280],
                        }
                    assert r["overlap_rows"] == (
                        expected.get(m, []) if (n, k) == (576, 7168) else []
                    )
                    row["overlap_rows"] = "+".join(map(str, r["overlap_rows"]))
                else:
                    assert r["overlap_rows"] == (
                        {4096: 2304, 8192: 4096}.get(m, 0)
                        if (n, k) == (576, 7168)
                        else 0
                    )
                    row["overlap_rows"] = r["overlap_rows"]
                row["changed"] = bool(r["overlap_rows"])
                if row["changed"]:
                    row["path"] = "Overlapped conversion + WMMA"
            if name == "mixed":
                row["changed"] = r["overlap_rows"] != control["overlap_rows"]
                assert row["changed"] == (key[1:] == (576, 7168) and m >= 2048)
            if name == "grid":
                row["changed"] = r["overlap_rows"] != control["overlap_rows"]
                assert row["changed"] == (key == (8192, 576, 7168))
            if name in ("kva", "ba", "rowwaves", "midrows"):
                assert r["overlap_rows"] == control["overlap_rows"]
                row["changed"] = changed
            if name == "interleave":
                assert r["overlap_rows"] == control["overlap_rows"]
                row["changed"] = r["interleaved"]
                if row["changed"]:
                    assert not r["columns"]
                    assert r["config"]["workgroup_split_k"] > 1
                    assert r["config"]["split_k"] == 1
            if name == "reciprocal":
                assert r["overlap_rows"] == control["overlap_rows"]
                row["changed"] = n <= 640 and row["path"] == "Fused WMMA"
            if name == "vectors":
                assert r["overlap_rows"] == control["overlap_rows"]
                cfg = r["config"]
                row["changed"] = (
                    not r["columns"]
                    and cfg["group_tile_m"] == 64
                    and cfg["split_k"] == 2
                    and cfg["workgroup_split_k"] == 1
                )
            if name == "pairs":
                assert variant(r)[:-1] == variant(control)[:-1]
                assert r["relative_l2"]["after"] == r["relative_l2"]["previous"]
                assert r["paired"] == (n == 96 and k == 5120 and m in (4096, 8192))
                row["paired"] = r["paired"]
            if name == "counters":
                assert variant(r)[:-2] == variant(control)[:-2]
                assert variant(r)[-1] == variant(control)[-1]
                row["retiled"] = changed_tile
                row["changed"] |= changed_tile
                assert r["clears"] == (r["config"]["split_k"] > 1 and not r["columns"])
                row["clears"] = r["clears"]
            if name == "streaming":
                row["stream_input"] = r["stream_input"]
                row["stream_weights"] = r["config"] != control["config"]
                row["changed"] = row["stream_input"] or row["stream_weights"]
                assert row["stream_weights"] == ((m, n, k) == (64, 7168, 5120))
                if row["stream_weights"]:
                    assert r["config"]["right_cache_modifier"] == 6
                assert row["stream_input"] == (
                    m == 64
                    and (
                        (n == 16384 and k in (3072, 5120))
                        or (n == 4096 and k == 14336)
                        or (n == 5120 and k in (6144, 14336, 17408, 32768))
                    )
                )
            if name == "panels":
                assert row["changed"] == (
                    (n == 96 and m in (64, 128, 256, 512, 4096, 8192))
                    or (n == 576 and 9 <= m <= 16)
                )
                if not row["changed"]:
                    assert r["relative_l2"]["after"] == r["relative_l2"]["previous"]
            if name == "striped":
                assert not row["changed"]
                row["changed"] = (
                    r["config"]["split_k"] == 2 and r["config"]["group_tile_m"] == 64
                )
                if not row["changed"]:
                    assert r["relative_l2"]["after"] == r["relative_l2"]["previous"]
            if name == "narrow":
                row["stream_words"] = (
                    row["path"] == "Fused WMMA" and n >= 4096 and 3072 <= k <= 6144
                )
                if not row["changed"]:
                    assert r["relative_l2"]["after"] == r["relative_l2"]["previous"]
                row["changed"] |= row["stream_words"]
            if name == "scales":
                row["changed"] |= row["path"] == "Fused WMMA" and k != 2048
                assert not row["changed"] or (3 <= m <= 8 and n >= 1024)
            if name == "tiles" and row["changed"]:
                assert not row["previous_columns"]
                if not r["columns"]:
                    assert (k, m, r["width"]) in ((7168, 512, 32), (32768, 128, 128))
                else:
                    assert r["columns"] == 32
            if name == "decode":
                row["changed"] |= bool(r["columns"])
        for side in ("before", middle, "after"):
            times = r[side + "_layer"]
            assert len(times) == 13 and min(times) > 0
            us = median(times)
            row[side + "_us"] = us
            row[side + "_ideal_pct"] = 100 * ref["layer_ideal_us"] / us
            row[side + "_fused_pct"] = ref["layer_fused_pct"] * ref["layer_us"] / us
            if side != "after":
                row[side + "_ratio"] = median(
                    a / b for a, b in zip(r["after_layer"], times, strict=True)
                )
        if includes(name, "geometry"):
            for limit in ("ideal", "fused"):
                budget = row["after_us"] * row[f"after_{limit}_pct"] / 85
                row[f"us_to_85_{limit}"] = max(0.0, row["after_us"] - budget)
        if name == "refined":
            prior = r.get("refined_layer")
            row["pre_split_us"] = row["pre_split_ratio"] = None
            if prior is not None:
                assert len(prior) == 13 and min(prior) > 0
                row["pre_split_us"] = median(prior)
                row["pre_split_ratio"] = median(
                    a / b for a, b in zip(r["after_layer"], prior, strict=True)
                )
        if has_probe:
            row.update(probe_layer_us=None, prepared_core_us=None, prepared_ratio=None)
            if key in prepared:
                probe = prepared[key]
                for field in (
                    "seed",
                    "rotation",
                    "shard",
                    "width",
                    "columns",
                    "config",
                ):
                    assert probe[field] == r[field]
                assert variant(probe) == variant(r)
                assert not probe["columns"] and probe["relative_l2"]["after"] < 0.005
                layer, core = probe["after_layer"], probe["after_core"]
                assert len(layer) == len(core) == 13 and min(layer + core) > 0
                row["probe_layer_us"] = median(layer)
                row["prepared_core_us"] = median(core)
                row["prepared_ratio"] = median(
                    c / t for c, t in zip(core, layer, strict=True)
                )
        rows.append(row)
    if name == "counters":
        assert sum(row["clears"] for row in rows) == 14
        assert sum(row["changed"] for row in rows) == 15
    if name == "vectors":
        assert sum(row["changed"] for row in rows) == 6
    if name == "chunks":
        assert sum(row["changed"] for row in rows) == 3
    if name == "reciprocal":
        assert sum(row["changed"] for row in rows) == 18
    if name == "interleave":
        assert sum(row["changed"] for row in rows) == 40
    if name == "ba":
        assert sum(row["changed"] for row in rows) == 8
    return rows


def coverage(rows, *, ideal=False):
    batches = [1, 16, 32, 64, 128, 256, 512, 2048, 8192]
    field = "after_ideal_pct" if ideal else "after_fused_pct"
    title = "Ideal hardware" if ideal else "Measured fused"
    values = {coords(r): r[field] for r in rows}
    lines = [
        f"### {title} roofline by projection",
        "",
        "Columns give M. **Bold** percentages fall below 85%. The last column counts all 21 batch sizes, including those omitted here.",
        "",
        "| Projection | N × K | " + " | ".join(map(str, batches)) + " | ≥85% |",
        "| --- | --- |" + " ---: |" * (len(batches) + 1),
    ]
    for n, k in sorted(PROJECTIONS):
        cells = []
        for m in batches:
            pct = values[m, n, k]
            cells.append(f"**{pct:.1f}%**" if pct < 85 else f"{pct:.1f}%")
        count = sum(values[m, n, k] >= 85 for m in TOKENS)
        lines.append(
            f"| {PROJECTIONS[n, k]} | {n} × {k} | "
            + " | ".join(cells)
            + f" | {count}/{len(TOKENS)} |"
        )
    return lines + [""]


def table(rows, name, middle):
    decimals = 2 if name == "retile" else 1
    label = "previous" if middle == "previous" else "tuned WMMA"
    short = "previous" if middle == "previous" else "WMMA"
    counts_label = (
        "The batch table counts" if includes(name, "chunks") else "The counts"
    )
    out = [
        "# R9700 · BF16 layer timing by batch",
        "",
        f"[Method and findings]({name}.md) · [Per-shape CSV](gfx1201-vllm-{name}.csv) · [Samples and ISA metadata](gfx1201-vllm-{name}.json.gz)",
        "",
        f"Time changes use the geometric mean of paired ratios. The two roofline columns show median percentages for the final selector. {counts_label} use the measured fused reference.",
        "",
    ]
    for version in VERSIONS:
        data = [r for r in rows if r["flydsl"] == version]
        out += [
            f"## FlyDSL {version}",
            "",
            f"| M | Cases | Time vs draft | Time vs {label} | Ideal | Fused | ≥85% draft | ≥85% {short} | ≥85% final |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for m in ["All", *TOKENS]:
            group = [r for r in data if m == "All" or r["m"] == m]
            times = [
                f"{(geometric_mean(r[s + '_ratio'] for r in group) - 1) * 100:+.{decimals}f}%"
                for s in ("before", middle)
            ]
            roofs = [
                f"{median(r['after_' + s + '_pct'] for r in group):.1f}%"
                for s in ("ideal", "fused")
            ]
            counts = [
                sum(r[s + "_fused_pct"] >= 85 for r in group)
                for s in ("before", middle, "after")
            ]
            out.append(
                "| "
                + " | ".join(map(str, [m, len(group), *times, *roofs, *counts]))
                + " |"
            )
        out.append("")
        if name in PATH_REPORTS:
            out.extend(
                [
                    "### Full-layer latency by execution path",
                    "",
                    "Each row uses only the shapes assigned to that path by the final selector.",
                    "",
                    "| Path | Cases | Time vs draft | Time vs previous | Ideal | Fused | ≥85% fused |",
                    "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for path in (
                "Fused dot",
                "Fused WMMA",
                "Conversion + WMMA",
                "Overlapped conversion + WMMA",
            ):
                group = [r for r in data if r["path"] == path]
                if not group:
                    continue
                change = [
                    f"{(geometric_mean(r[s + '_ratio'] for r in group) - 1) * 100:+.{decimals}f}%"
                    for s in ("before", "previous")
                ]
                out.append(
                    f"| {path} | {len(group)} | {change[0]} | {change[1]} | "
                    f"{median(r['after_ideal_pct'] for r in group):.1f}% | "
                    f"{median(r['after_fused_pct'] for r in group):.1f}% | "
                    f"{sum(r['after_fused_pct'] >= 85 for r in group)} |"
                )
            out.append("")
        if includes(name, "chunks"):
            out.extend(coverage(data, ideal=True))
        if middle == "previous":
            out.extend(coverage(data))
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, nargs=2, metavar=("FLYDSL_041", "FLYDSL_055")
    )
    parser.add_argument("--backend", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--refine",
        action="store_true",
        help="Use the follow-up run with the previous dispatch as middle control",
    )
    group.add_argument(
        "--decode",
        action="store_true",
        help="Compare the revised dot layout with the split-K selector",
    )
    group.add_argument(
        "--eight",
        action="store_true",
        help="Compare eight-row conversion against the decode selector",
    )
    group.add_argument(
        "--retile",
        action="store_true",
        help="Compare WMMA schedules against the eight-row selector",
    )
    group.add_argument(
        "--scales",
        action="store_true",
        help="Compare packed group-scale loads against the previous WMMA selector",
    )
    group.add_argument(
        "--tiles",
        action="store_true",
        help="Compare two WMMA tiles and wider FP8 conversion against packed scale loads",
    )
    group.add_argument(
        "--geometry",
        action="store_true",
        help="Compare WMMA geometry against the two-tile selector",
    )
    parser.add_argument(
        "--narrow",
        action="store_true",
        help="Compare short batches on narrow projections",
    )
    parser.add_argument(
        "--striped",
        action="store_true",
        help="Compare alternating K stages on two-way split-K tiles",
    )
    parser.add_argument(
        "--panels", action="store_true", help="Compare fused narrow projections"
    )
    parser.add_argument(
        "--streaming",
        action="store_true",
        help="Compare streaming BF16 and packed weight loads on 64-row tiles",
    )
    parser.add_argument(
        "--counters",
        action="store_true",
        help="Compare split-K initialization during conversion",
    )
    parser.add_argument(
        "--pairs",
        action="store_true",
        help="Compare paired LDS reductions on narrow projections",
    )
    parser.add_argument(
        "--overlap",
        action="store_true",
        help="Compare overlapped activation conversion for KV-A prefill",
    )
    parser.add_argument(
        "--vectors",
        action="store_true",
        help="Compare token-scale loading on split-K tiles",
    )
    parser.add_argument(
        "--chunks",
        action="store_true",
        help="Compare pipelined KV-A row ranges",
    )
    parser.add_argument(
        "--reciprocal",
        action="store_true",
        help="Compare narrow WMMA with split reciprocal and parallel maxima",
    )
    parser.add_argument(
        "--interleave",
        action="store_true",
        help="Compare alternating K stages inside a workgroup",
    )
    parser.add_argument(
        "--kva",
        action="store_true",
        help="Compare the narrow KV-A workgroup tiles",
    )
    parser.add_argument(
        "--ba",
        action="store_true",
        help="Compare narrow dot and BA fused WMMA paths",
    )
    parser.add_argument(
        "--grid",
        action="store_true",
        help="Compare KV-A prefill chunk sizes",
    )
    parser.add_argument(
        "--rowwaves",
        action="store_true",
        help="Compare row waves and double buffering at M=64",
    )
    parser.add_argument(
        "--midrows",
        action="store_true",
        help="Compare tile heights and wave grids for M=33–64",
    )
    parser.add_argument(
        "--mixed",
        action="store_true",
        help="Compare 128 and 256 threads in KV-A prefill",
    )
    args = parser.parse_args()
    name, middle = ("refined", "previous") if args.refine else ("dispatch", "wmma")
    if args.decode:
        name, middle = "decode", "previous"
    if args.eight:
        name, middle = "eight", "previous"
    if args.retile:
        name, middle = "retile", "previous"
    if args.scales:
        name, middle = "scales", "previous"
    if args.tiles:
        name, middle = "tiles", "previous"
    if args.geometry:
        name, middle = "geometry", "previous"
    if args.narrow:
        name, middle = "narrow", "previous"
    if args.striped:
        name, middle = "striped", "previous"
    if args.panels:
        name, middle = "panels", "previous"
    if args.streaming:
        name, middle = "streaming", "previous"
    if args.counters:
        name, middle = "counters", "previous"
    if args.pairs:
        name, middle = "pairs", "previous"
    if args.overlap:
        name, middle = "overlap", "previous"
    if args.vectors:
        name, middle = "vectors", "previous"
    if args.chunks:
        name, middle = "chunks", "previous"
    if args.reciprocal:
        name, middle = "reciprocal", "previous"
    if args.interleave:
        name, middle = "interleave", "previous"
    if args.kva:
        name, middle = "kva", "previous"
    if args.ba:
        name, middle = "ba", "previous"
    if args.grid:
        name, middle = "grid", "previous"
    if args.mixed:
        name, middle = "mixed", "previous"
    if args.midrows:
        name, middle = "midrows", "previous"
    if args.rowwaves:
        name, middle = "rowwaves", "previous"
    archive = HERE / f"gfx1201-vllm-{name}.json.gz"
    if args.data:
        if args.backend is None:
            parser.error("--backend is required with --data")
        runs = {
            v: collect(p, args.backend)
            for v, p in zip(VERSIONS, args.data, strict=True)
        }
    else:
        runs = json.loads(gzip.decompress(archive.read_bytes()))
    base = analyze(json.loads(gzip.decompress(RAW.read_bytes())))
    control = HERE / "gfx1201-vllm-refined.json.gz" if args.decode else WMMA
    if args.eight:
        control = HERE / "gfx1201-vllm-decode.json.gz"
    if args.retile:
        control = HERE / "gfx1201-vllm-eight.json.gz"
    if args.scales:
        control = HERE / "gfx1201-vllm-retile.json.gz"
    if args.tiles:
        control = HERE / "gfx1201-vllm-scales.json.gz"
    if args.geometry:
        control = HERE / "gfx1201-vllm-tiles.json.gz"
    if args.narrow:
        control = HERE / "gfx1201-vllm-geometry.json.gz"
    if args.striped:
        control = HERE / "gfx1201-vllm-narrow.json.gz"
    if args.panels:
        control = HERE / "gfx1201-vllm-striped.json.gz"
    if args.streaming:
        control = HERE / "gfx1201-vllm-panels.json.gz"
    if args.counters:
        control = HERE / "gfx1201-vllm-streaming.json.gz"
    if args.pairs:
        control = HERE / "gfx1201-vllm-counters.json.gz"
    if args.overlap:
        control = HERE / "gfx1201-vllm-pairs.json.gz"
    if args.vectors:
        control = HERE / "gfx1201-vllm-overlap.json.gz"
    if args.chunks:
        control = HERE / "gfx1201-vllm-vectors.json.gz"
    if args.reciprocal:
        control = HERE / "gfx1201-vllm-chunks.json.gz"
    if args.interleave:
        control = HERE / "gfx1201-vllm-reciprocal.json.gz"
    if args.kva:
        control = HERE / "gfx1201-vllm-interleave.json.gz"
    if args.ba:
        control = HERE / "gfx1201-vllm-kva.json.gz"
    if args.grid:
        control = HERE / "gfx1201-vllm-ba.json.gz"
    if args.rowwaves:
        control = HERE / "gfx1201-vllm-grid.json.gz"
    if args.midrows:
        control = HERE / "gfx1201-vllm-rowwaves.json.gz"
    if args.mixed:
        control = HERE / "gfx1201-vllm-midrows.json.gz"
    tuned = json.loads(gzip.decompress(control.read_bytes()))
    if args.narrow:
        # The prefill follow-up reran only BA. Recover the dispatch used
        # by the control, keeping timings from the new paired experiment.
        prefill = json.loads(
            gzip.decompress((HERE / "gfx1201-vllm-prefill.json.gz").read_bytes())
        )
        for v, key in zip(VERSIONS, ("ba41", "ba13"), strict=True):
            ba = {coords(r): r for r in prefill[key] if r["gpu"] == 0}
            assert len(ba) == len(TOKENS)
            for r in tuned[v]["rows"]:
                if coords(r) in ba:
                    prev = ba[coords(r)]
                    assert prev["config"] == r["config"]
                    r["width"], r["columns"] = prev["width"], prev["columns"]
    first, second = (runs[v] for v in VERSIONS)
    assert first["sha256"] == second["sha256"]
    assert {coords(r): (variant(r), wmma_variant(r)) for r in first["rows"]} == {
        coords(r): (variant(r), wmma_variant(r)) for r in second["rows"]
    }
    rows = [
        row
        for v in VERSIONS
        for row in summarize(v, runs[v], base, tuned[v], name, middle)
    ]
    if args.data:
        archive.write_bytes(
            gzip.compress(json.dumps(runs, separators=(",", ":")).encode(), mtime=0)
        )
    with (HERE / f"gfx1201-vllm-{name}.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()}
            )
    (HERE / f"{name}-tables.md").write_text(table(rows, name, middle))


if __name__ == "__main__":
    main()
