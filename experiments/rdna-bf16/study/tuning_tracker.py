"""Add the current routes and serving evidence to the user's existing tracker.

Original target, profile, notes and run log sheets are preserved. Only the
named sheets owned by this script can be refreshed.
"""

import argparse
import collections
import csv
import hashlib
import os
import tempfile
import textwrap
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.hyperlink import Hyperlink

import replay_evidence
import shape_coverage as coverage
from ceilings import calibrations
from hc_gated import evidence as hc_evidence
from measurements import export, heads, shapes
from shared_mlp import policies as shared_policies

root = Path(__file__).resolve().parent
original = root / "RDNA-BF16-tracker.xlsx"
owned = (
    "Tuning",
    "Active routes",
    "Shape coverage",
    "TP2 heads",
    "Dual outputs",
    "Replays",
    "Accuracy",
    "HC fusion",
    "Shared expert",
    "Device calibration",
    "Serving",
)
shape_title = "Shape coverage    /    BF16 weights by caller and mode"
tp_title = "Inkling 2    /    two-rank FP32 heads"
pair_title = "Qwen4    /    paired GDN and QSA projections"
replay_title = "Qwen4    /    120-projection graph replays"
hc_title = "Qwen4    /    hyper-connection up projection and gated mean"
shared_title = "Qwen4    /    shared expert projection and gating"
quality_title = "Qwen4    /    fixed-prefix accuracy"
archs = coverage.ARCHES
blue = "142D43"
teal = "116862"
sand = "FDE9C0"
navy = "22465D"
light = "ECF5F7"
ink = "183243"
gray = "577383"
flat = "F7FAFC"
mint = "E2F4EA"
orange = "974F19"
white = "FFFFFF"


def fill(rgb):
    return PatternFill("solid", fgColor=rgb)


def font(col=ink, bold=False, size=11):
    return Font(name="Calibri", size=size, bold=bold, color=col)


def base(ws, widths, tab=teal):
    ws.sheet_view.showGridLines = False
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.sheet_properties.tabColor = tab
    ws.sheet_view.zoomScale = 90
    for j, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.sheet_format.defaultRowHeight = 18


def band(ws, i, text, n, c=blue, pt=14):
    ws.merge_cells(start_row=i, start_column=1, end_row=i, end_column=n)
    cell = ws.cell(i, 1, text)
    cell.fill = fill(c)
    cell.font = font(white, True, pt)
    cell.alignment = Alignment(vertical="center", indent=1)
    ws.row_dimensions[i].height = 30 if pt >= 14 else 24


def group_header(ws, i, first, last, label, color):
    ws.merge_cells(start_row=i, start_column=first, end_row=i, end_column=last)
    cell = ws.cell(i, first, label)
    cell.font = font(white, True, 11)
    cell.fill = fill(color)
    cell.alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[i].height = 23


def note(ws, i, text, n, rows=1):
    ws.merge_cells(start_row=i, start_column=1, end_row=i, end_column=n)
    x = ws.cell(i, 1, text)
    x.font = font(gray, False, 11)
    x.fill = fill(light)
    x.alignment = Alignment(vertical="center", wrap_text=True, indent=1)
    ws.row_dimensions[i].height = 20 * rows + 5


def header(ws, i, names):
    for j, title in enumerate(names, 1):
        c = ws.cell(i, j, title)
        c.font = font(white, True, 10)
        c.fill = fill(navy)
        c.alignment = Alignment(
            horizontal="left", vertical="center", indent=1, wrap_text=True
        )
    ws.row_dimensions[i].height = 36


def num(val):
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return int(f) if f == int(f) else f
    except (TypeError, ValueError):
        return val


def record(ws, i, values, percent=(), error=(), wide=()):
    face = font(size=10)
    alt = fill(flat if i % 2 else white)
    for j, v in enumerate(values, 1):
        if j in percent and v not in (None, "", "Stock", "No result"):
            v = float(v) / 100
        cell = ws.cell(i, j, v)
        cell.font = face
        cell.fill = alt
        if v in ("Stock", "No result"):
            cell.font = font(gray, False, 10)
            cell.fill = fill(light)
        elif j in percent:
            cell.number_format = "0.0%;[Red](0.0%);0.0%"
        elif j in error:
            cell.number_format = "0.00E+00"
        elif j in wide or isinstance(v, float):
            cell.number_format = "#,##0.00"
        if j == 1:
            cell.font = font(teal, True, 10)
    ws.row_dimensions[i].height = 18


def highlight(ws, col, start, end):
    if end < start:
        return
    ws.conditional_formatting.add(
        f"{col}{start}:{col}{end}",
        ColorScaleRule(
            start_type="num",
            start_value=0,
            start_color="FAFBFB",
            mid_type="num",
            mid_value=0.12,
            mid_color="C7EBDD",
            end_type="num",
            end_value=0.4,
            end_color="69C5AE",
        ),
    )


def home(ws, rows, reviewed=None):
    base(ws, [29, 14, 12, 14, 15, 13, 14, 14, 16, 18, 14, 14])
    band(ws, 1, "RDNA    /    BF16 linear performance", 12)
    note(
        ws,
        2,
        "175 eligible weight shapes across the two BF16 catalogs. The existing Targets tab also tracks 16 guarded paths and 22 FP8-only geometries.",
        12,
    )
    names = [
        "Active routes",
        "Device calibration",
        "Serving",
        "Targets",
        "Cases",
        "Run log",
        "Inkling",
        "Qwen4",
        "Guide",
        "Decode dispatch",
        "Shape coverage",
        "TP2 heads",
    ]
    for j, n in enumerate(names, 1):
        cell = ws.cell(3, j, n)
        cell.hyperlink = Hyperlink(ref=cell.coordinate, location=f"'{n}'!A1", display=n)
        cell.fill = fill(teal)
        cell.font = font(white, True, 10)
        cell.alignment = Alignment(
            horizontal="center", vertical="center", wrap_text=True
        )
    ws.row_dimensions[3].height = 30
    header(
        ws,
        5,
        [
            "GPU",
            "ISA",
            "Devices",
            "N,K pairs",
            "vLLM graph",
            "vLLM eager",
            "F.linear graph",
            "F.linear eager",
            "MM graph",
            "MM eager",
            "FP32 head eager",
            "Of which fused",
        ],
    )
    allrefs = list(calibrations())
    for i, arch in enumerate(archs, 6):
        gpu = [r for r in allrefs if r["arch"] == arch]
        subset = [r for r in rows if r["arch"] == arch]
        c = collections.Counter((r["source"], r["mode"]) for r in subset)
        record(
            ws,
            i,
            [
                gpu[0]["model"],
                arch,
                len(gpu),
                len({r["id"] for r in subset}),
                *[
                    c[src, mode]
                    for src in ("vllm", "functional", "mm")
                    for mode in ("graph", "eager")
                ],
                len(
                    {
                        r["key"]
                        for r in subset
                        if r["source"] in heads and r["mode"] == "eager"
                    }
                ),
                c["capped", "eager"],
            ],
        )
    note(
        ws,
        9,
        "Counts include TP shards and distinct weight strides. Each FP32 head shape and stride counts once, even when both soft cap implementations are available. The last column shows the fused subset.",
        10,
        2,
    )
    group_header(ws, 9, 11, 12, "HC fusion", teal)
    ws["K9"].hyperlink = Hyperlink(
        ref="K9", location="'HC fusion'!A1", display="HC fusion"
    )
    group_header(ws, 10, 11, 12, "Shared expert", navy)
    ws["K10"].hyperlink = Hyperlink(
        ref="K10", location="'Shared expert'!A1", display="Shared expert"
    )
    band(
        ws,
        11,
        "Common per-rank calls    /    operator latency saved versus stock",
        10,
        teal,
        12,
    )
    group_header(ws, 11, 11, 12, "Dual outputs", navy)
    ws["K11"].hyperlink = Hyperlink(
        ref="K11", location="'Dual outputs'!A1", display="Dual outputs"
    )
    note(
        ws,
        12,
        "Heads include rank-local logits processing. Qwen4 converts BF16 to FP32. Inkling 2 uses FP32 output and a soft cap of 30. A dagger (†) marks a fused cap. Stock means a measured fallback. No result means this exact case is absent from the reports.",
        10,
        2,
    )
    for j, name in enumerate(("Replays", "Accuracy"), 11):
        x = ws.cell(12, j, name)
        x.hyperlink = Hyperlink(ref=x.coordinate, location=f"'{name}'!A1", display=name)
        x.fill = fill(teal)
        x.font = font(white, True, 10)
        x.alignment = Alignment(horizontal="center", vertical="center")
    header(
        ws,
        13,
        [
            "Model and projection",
            "Mode",
            "Caller",
            "M",
            "N",
            "K",
            "gfx1151",
            "gfx1100",
            "gfx1201",
            "Shape ID",
        ],
    )
    table = {
        (r["arch"], r["id"], r["m"], r["stride"], r["source"], r["mode"]): r
        for r in rows
    }
    i = 14
    for title, sid, ms, src, mode in [
        ("Qwen4 LM head", 4, [1, 2, 4, 8, 16, 32, 64, 128], "vllm", "eager"),
        (
            "Qwen4 GDN QKVZ",
            109,
            [1, 2, 4, 8, 16, 64, 128, 512, 2048, 8192],
            "vllm",
            "graph",
        ),
        ("Qwen4 QSA QKV", 110, [1, 4, 8, 16, 128, 512, 2048], "vllm", "graph"),
        ("Qwen4 attention out", 24, [1, 4, 8, 16, 128, 512, 2048], "vllm", "graph"),
        ("Qwen4 PLE KV", 120, [4, 8, 16, 512, 2048], "vllm", "graph"),
        ("Qwen4 shared down", 112, [1, 4, 8, 16, 512, 2048], "vllm", "graph"),
        ("Inkling 2 Mini LM head", 128, [1, 4, 8, 16, 64, 128], "logits", "eager"),
        ("Inkling 2 Small LM head", 143, [1, 4, 8, 16, 64, 128], "logits", "eager"),
        (
            "Inkling 2 Mini QKVR",
            126,
            [1, 4, 8, 16, 64, 512, 2048],
            "functional",
            "graph",
        ),
        (
            "Inkling 2 Small QKVR",
            141,
            [1, 4, 8, 16, 64, 512, 2048],
            "functional",
            "graph",
        ),
        ("DSpark Mini QKV", 163, [1, 4, 8, 16, 64, 512], "functional", "graph"),
        ("Inkling sink down", 147, [1, 4, 8, 16, 64, 512], "mm", "graph"),
    ]:
        n, k = int(shapes[sid]["n"]), int(shapes[sid]["k"])
        for m in ms:
            savings = []
            fused = []
            for arch in archs:
                stride = (
                    k + 64
                    if arch != "gfx1201"
                    and k % 1024 == 0
                    and src in ("vllm", "functional")
                    else k
                )
                row = table.get((arch, sid, m, stride, src, mode))
                if src == "logits":
                    row = table.get((arch, sid, m, stride, "capped", mode), row)
                    if row and row["source"] == "capped":
                        fused.append(7 + len(savings))
                key = f"{arch}/{m}/{n}/{k}/{stride}"
                tested = reviewed is None or (arch, src, mode, key) in reviewed
                savings.append(
                    row["saved_pct"] if row else "Stock" if tested else "No result"
                )
            record(
                ws,
                i,
                [
                    title,
                    mode,
                    {"functional": "F.linear", "logits": "FP32 head"}.get(src, src),
                    m,
                    n,
                    k,
                    *savings,
                    sid,
                ],
                (7, 8, 9),
            )
            for col in fused:
                ws.cell(i, col).number_format = '0.0%" †";[Red](0.0%)" †";0.0%" †"'
            i += 1
    ws.auto_filter.ref = f"A13:J{i - 1}"
    ws.freeze_panes = "C4"
    for col in "GHI":
        highlight(ws, col, 14, i - 1)
    note(
        ws,
        i + 1,
        "Graph rows at large M describe a captured kernel. Ordinary prefills above the configured graph sizes need an eager entry. The Active routes tab lists each mode separately.",
        10,
        2,
    )
    note(
        ws,
        i + 2,
        "Decode dispatch and Rotating weights retain the initial four-batch study for comparison. The current selector uses the Active routes evidence.",
        10,
        2,
    )


def linewrap(label, width):
    return textwrap.fill(label, width, break_on_hyphens=False)


def m_cells(tested):
    grouped = collections.defaultdict(list)
    for r in tested:
        code = "screen" if r["stage"] == "screen" else r["decision"]
        grouped[code].append(r["m"])
    selected = linewrap(coverage.m_values(grouped["selected"]), 20)
    other = [
        linewrap(label + coverage.m_values(grouped[code]), 20)
        for code, label in (
            ("stock", ""),
            ("screen", "Screen "),
            ("plain", "Plain "),
            ("pending", "Pending "),
        )
        if grouped[code]
    ]
    return selected or "—", "\n".join(other) or "—"


def shape_sheet(ws, records):
    base(ws, [7, 29, 10, 9, 13, 10] + [9, 22, 22] * 3)
    ws.sheet_view.zoomScale = 75
    band(ws, 1, shape_title, 15)
    note(
        ws,
        2,
        "M counts input rows. Graph trials cover a broad grid. Serving uses graph routes only at captured sizes. Eager validation checks a subset separately. An omitted M has no report for that caller, mode and stride. Multiple layouts appear in descending stride order for each GPU.",
        15,
        2,
    )
    note(
        ws,
        3,
        "Fallback uses stock unless marked Plain, which keeps the approved FP32 head and separate soft cap. Screen means stock after screening only. Fused cap measures one rank. See TP2 heads for collectives, Active routes for timings and coverage.csv for each decision.",
        15,
        2,
    )
    group_header(ws, 4, 1, 6, f"{len(shapes)} distinct N × K pairs per rank", blue)
    for j, arch in enumerate(archs):
        seen = {r["id"] for r in records if r["arch"] == arch}
        wins = {
            r["id"]
            for r in records
            if r["arch"] == arch and r["decision"] == "selected"
        }
        group_header(
            ws,
            4,
            7 + j * 3,
            9 + j * 3,
            f"{arch}    /    {len(seen)} shapes reviewed    /    {len(wins)} active",
            (teal, navy, teal)[j],
        )
    header(
        ws,
        5,
        ["ID", "Model or role", "N", "K", "Caller", "Mode"]
        + ["Stride", "Approved M", "Fallback M"] * 3,
    )
    covered = 0
    for i, (shape, src, mode, extra, arch_rows) in enumerate(
        coverage.groups(records), 6
    ):
        names = shape["source"].split(" | ")
        role = names[0].replace("target lm_head", "LM head")
        if "/" in role.split()[0]:
            role = role.split("/", 1)[1]
        if shape["kind"] == "head" and "LM head" not in role:
            role += " · LM head"
        if int(shape["id"]) in (127, 128, 142, 143):
            role += {"vllm": " · BF16 only", "functional": " · DSpark"}.get(src, "")
        if len(names) > 1:
            role += f" +{len(names) - 1}"
        values = [
            int(shape["id"]),
            linewrap(role, 26),
            int(shape["n"]),
            int(shape["k"]),
            coverage.CALLERS[src],
            mode,
        ]
        for pitch, tested in arch_rows:
            covered += len(tested)
            if tested:
                values.extend((pitch, *m_cells(tested)))
            elif pitch or not extra:
                values.extend((pitch, "No result", None))
            else:
                values.extend((None, None, None))
        record(ws, i, values)
        lines = max(str(v).count("\n") + 1 for v in values)
        ws.row_dimensions[i].height = 16 * lines + 6
        for j, v in enumerate(values, 1):
            cell = ws.cell(i, j)
            cell.alignment = Alignment(vertical="center", wrap_text=True)
            if j >= 7 and v not in (None, "—", "No result"):
                if j % 3 == 2:
                    cell.fill = fill(mint)
                    cell.font = font(teal, True, 10)
                elif j % 3 == 0:
                    cell.font = font(gray, False, 10)
    assert covered == len(records)
    ws.auto_filter.ref = f"A5:O{ws.max_row}"
    ws.freeze_panes = "G6"


def routes(ws, rows):
    fields = [
        ("arch", "ISA", 12),
        ("id", "ID", 8),
        ("source", "Caller", 14),
        ("mode", "Mode", 12),
        ("m", "M", 9),
        ("n", "N", 11),
        ("k", "K", 10),
        ("stride", "Weight stride", 12),
        ("kernel", "Kernel", 15),
        ("control_us", "Stock µs", 14),
        ("active_us", "FlyDSL µs", 14),
        ("saved_pct", "Saved", 11),
        ("warm_control_us", "Repeat stock µs", 14),
        ("warm_active_us", "Repeat FlyDSL µs", 14),
        ("warm_saved_pct", "Repeat saved", 12),
        ("rotations", "Weights", 11),
        ("rotate_control_us", "Rotation stock µs", 14),
        ("rotate_active_us", "Rotation FlyDSL µs", 14),
        ("rotate_saved_pct", "Rotation saved", 12),
        ("prior_us", "Prior µs", 12),
        ("vs_prior_pct", "vs prior", 11),
        ("weight_gbs", "Weight GB/s", 14),
        ("logical_tflops", "TFLOP/s", 13),
        ("ideal_limit", "Ideal limit", 12),
        ("reference_pct", "% of reference", 13),
        ("gpus", "GPUs", 9),
        ("rounds", "Rounds", 10),
        ("rel_l2_stock", "L2 vs stock", 14),
        ("rel_l2_fp32", "L2 vs FP32", 14),
        ("model", "Source model or role", 75),
        ("key", "Lookup key", 39),
        ("config", "Exact configuration", 80),
        ("runs", "Run IDs", 29),
        ("evidence", "Source file", 35),
        ("output_dtype", "GEMM output", 15),
        ("error_basis", "Numerical control", 38),
        ("prior_candidate_us", "FlyDSL µs in prior test", 18),
        ("prior_kernel", "Prior kernel", 18),
    ]
    base(ws, [w for _, _, w in fields])
    band(ws, 1, "Active routes    /    per-call timings and exact selector entries", 14)
    note(
        ws,
        2,
        "The discrete GPU summaries average both cards. Compare rows for the same caller and layout. Capped heads fuse the soft cap of 30. The last two columns show the separate comparison with the previous FP32 kernel or stock fallback.",
        14,
        2,
    )
    header(ws, 3, [n for _, n, _ in fields])
    for i, row in enumerate(rows, 4):
        values = [
            num(row[key]) if key in ("rounds", "rotations", "gpus") else row[key]
            for key, _, _ in fields
        ]
        record(ws, i, values, (12, 15, 19, 21, 25), (28, 29), (10, 11, 13, 14, 37))
    for col in ("L", "O", "S"):
        highlight(ws, col, 4, len(rows) + 3)
    ws.auto_filter.ref = f"A3:{get_column_letter(len(fields))}{len(rows) + 3}"
    ws.freeze_panes = "F4"


def limits(ws):
    base(ws, [29, 14, 10, 16, 16, 18, 18, 15, 15, 15])
    band(ws, 1, "Device calibration    /    sustained independent microbenchmarks", 10)
    note(
        ws,
        2,
        "Best median per GPU. The checksum reads 1 GiB and writes small per-wave checksums. Copy counts both reads and writes. WMMA repeats verified BF16 products of register fragments with FP32 accumulation.",
        10,
        2,
    )
    header(
        ws,
        4,
        [
            "GPU",
            "ISA",
            "GPU ID",
            "Read GB/s",
            "Copy GB/s",
            "Square TFLOP/s",
            "WMMA TFLOP/s",
            "Square N",
            "WMMA tile",
            "Effective K",
        ],
    )
    for i, r in enumerate(calibrations(), 5):
        record(
            ws,
            i,
            [
                r[k]
                for k in (
                    "model",
                    "arch",
                    "device",
                    "read_gbs",
                    "copy_gbs",
                    "square_tflops",
                    "wmma_tflops",
                    "square_n",
                    "wave_tile",
                    "wave_k",
                )
            ],
            wide=(4, 5, 6, 7),
        )
    note(
        ws,
        11,
        "The Active routes reference uses the slower of two ideal operations, one read of the BF16 inputs and weights or 2 × M × N × K math operations. It omits output writes, logits conversion, communication, and launch overhead.",
        10,
        2,
    )
    note(
        ws,
        12,
        "Cache reuse, clocks and device variation can push an observed ratio over 100%. Use it to identify headroom. Neither this ratio nor TFLOP/s predicts server tokens per second.",
        10,
        2,
    )
    ws.freeze_panes = "D5"


def tp_values(r):
    """Use the stock pair corresponding to the actual two-rank path."""

    def times(pair):
        return [
            num(r[pair + "_" + field])
            for field in ("control_us", "candidate_us", "saved_pct", "warm_saved_pct")
        ]

    def errors(phase):
        return int(r[phase + "_argmax_changes"]), float(r[phase + "_rel_l2"])

    context = [
        r["arch"],
        int(r["id"]),
        "Mini" if int(r["id"]) == 127 else "Small",
        int(r["m"]),
        r["collective"].replace("_", "-"),
        int(r["rounds"]),
    ]
    path = r["active_path"]
    post = [
        "FlyDSL" if r["plain"] else "Fallback",
        *times("stock_vs_after"),
        "Pass" if r["post_beats_stock"] else "Fail",
        *errors("post"),
    ]
    pre = ["No trial"] + [None] * 9
    if r["capped"]:
        pre = [
            "Active" if path == "pre" else "Experimental",
            *times("after_vs_before"),
            num(r["stock_vs_before_saved_pct"]),
            num(r["stock_vs_before_warm_saved_pct"]),
            *errors("pre"),
            "Pass" if r["pre_beats_both"] else "Fail",
        ]
    if path == "pre":
        active = ["Pre · fused", *times("stock_vs_before"), "Pass", *errors("pre")]
    elif path == "stock":
        active = ["Stock", post[1], None, None, None, "Stock", None, None]
    else:
        active = ["Post · FlyDSL" if r["plain"] else "Post · stock", *post[1:]]
    return context + active + pre + post


def tp_sheet(ws, results):
    context = [12, 6, 9, 8, 13, 12]
    active = [15, 12, 12, 11, 11, 10, 12, 12]
    trial = [16, 12, 12, 11, 11, 11, 11, 12, 12, 10]
    base(ws, context + active + trial + active)
    ws.sheet_view.zoomScale = 75
    band(ws, 1, tp_title, 14)
    note(
        ws,
        2,
        "Each rank projects 100,512 logits (Mini K = 2,304, Small K = 4,608). Pre caps locally before the collective and must beat both controls. Post caps after the collective. Stock uses the control time and leaves active savings blank.",
        14,
        2,
    )
    note(
        ws,
        3,
        "Times average two run medians using the slower rank per sample. Repeat follows the evicted test. Both runs must clear the thresholds in both conditions with unchanged top IDs. The trial panels retain failed candidates and use separately paired controls.",
        14,
        2,
    )
    group_header(ws, 4, 1, 6, "Two participating GPUs", blue)
    group_header(ws, 4, 7, 14, "Active path    /    measured against stock", teal)
    group_header(
        ws, 4, 15, 24, "Pre-gather trial    /    independent comparisons", navy
    )
    group_header(
        ws, 4, 25, 32, "Post-gather trial    /    measured against stock", teal
    )
    header(
        ws,
        5,
        [
            "ISA",
            "ID",
            "Head",
            "M",
            "Collective",
            "Rounds",
            "Path",
            "Stock µs",
            "Active µs",
            "Saved",
            "Repeat saved",
            "Gate",
            "Top ID changes",
            "Rel. L2",
            "Pre-gather",
            "Post µs",
            "Pre µs",
            "vs Post",
            "Repeat vs Post",
            "vs stock",
            "Repeat vs stock",
            "Top ID changes",
            "Rel. L2",
            "Both gates",
            "Post-gather",
            "Stock µs",
            "Post µs",
            "vs stock",
            "Repeat vs stock",
            "Gate",
            "Top ID changes",
            "Rel. L2",
        ],
    )
    if not results:
        note(ws, 6, "No completed two-rank reports are available in this preview.", 14)
    for i, r in enumerate(results, 6):
        record(
            ws,
            i,
            tp_values(r),
            (10, 11, 18, 19, 20, 21, 28, 29),
            (14, 23, 32),
            (8, 9, 16, 17, 26, 27),
        )
        for j in (12, 15, 24, 30):
            c = ws.cell(i, j)
            if c.value:
                c.fill = fill(
                    mint
                    if c.value in ("Active", "Pass")
                    else light
                    if c.value in ("No trial", "Stock")
                    else sand
                )
    if results:
        ws.auto_filter.ref = f"A5:AF{ws.max_row}"
    ws.freeze_panes = "G6"


def pair_sheet(ws, results):
    context = [12, 11, 7, 7, 10, 18, 24]
    timing = [12, 13, 12, 11, 13]
    evidence = [14, 17, 17, 10, 11, 14, 14, 49]
    for field in ("evidence", "rotation", "config"):
        chars = max((len(r[field]) for r in results), default=0)
        evidence.append(min(255, max(38, chars + 6)))
    base(ws, context + timing * 2 + [11] + timing + evidence)
    ws.sheet_view.zoomScale = 75
    band(ws, 1, pair_title, 17)
    note(
        ws,
        2,
        "Graph replay per rank at K = 2,048. GDN combines QKVZ and BA (TP1 12,288 + 64 columns, TP2 6,144 + 32). QSA combines QKV and the indexer (TP1 9,216 + 640, TP2 4,608 + 640). Pair uses one launch. Separate uses each projection’s independent selector.",
        17,
        2,
    )
    note(
        ws,
        3,
        "Times average two run medians in µs per layer and exclude TP communication. Green shows the selected path. Savings compare it with stock and separate calls. A separate decision names the failed test. Rotation requires a single-layer win.",
        17,
        2,
    )
    counts = []
    for family in ("GDN", "QSA"):
        selected = [r["selected"] for r in results if r["family"] == family]
        total = (
            f"{sum(selected)} of {len(selected)} selected" if selected else "no report"
        )
        counts.append(f"{family}    {total}")
    group_header(ws, 4, 1, 7, "    /    ".join(counts), blue)
    group_header(ws, 4, 8, 12, "Evicted    /    one layer", teal)
    group_header(ws, 4, 13, 17, "Hot    /    one layer", navy)
    group_header(ws, 4, 18, 23, "Rotation    /    30 GDN or 10 QSA layers", teal)
    group_header(
        ws, 4, 24, 34, "Independent routes, trial configuration and evidence", navy
    )
    controls = ["Stock µs", "Separate µs", "Pair trial µs", "vs stock", "vs separate"]
    header(
        ws,
        5,
        ["ISA", "Family", "TP", "M", "Stride", "Pair kernel", "Decision"]
        + controls * 2
        + ["Layers"]
        + controls
        + [
            "Shape IDs",
            "Main kernel",
            "Aux kernel",
            "Order",
            "Rounds",
            "Max L2 vs stock",
            "Max L2 vs FP32",
            "Key",
            "Single-layer runs",
            "Rotation runs",
            "Trial configuration",
        ],
    )
    if not results:
        note(ws, 6, "No completed dual-output reports are available yet.", 17)
    decisions = {
        "pair": "Pair",
        "independent_rotation": "Separate · rotation",
        "independent_validation": "Separate · validation",
    }
    for i, r in enumerate(results, 6):
        times = r["timing"]
        values = [
            r["arch"],
            r["family"],
            r["tp"],
            r["m"],
            r["stride"],
            r["kernel"],
            decisions[r["decision"]],
            *times["read"],
            *times["warm"],
            r["layers"] or None,
            *times.get("rotate", [None] * 5),
            r["ids"],
            *r["prior"],
            r["order"],
            r["rounds"],
            *r["errors"],
            r["key"],
            r["evidence"],
            r["rotation"],
            r["config"],
        ]
        record(
            ws,
            i,
            values,
            (11, 12, 16, 17, 22, 23),
            (29, 30),
            (8, 9, 10, 13, 14, 15, 19, 20, 21),
        )
        for j in (8, 13, 19):
            cell = ws.cell(i, j + (2 if r["selected"] else 1))
            if cell.value is not None:
                cell.fill = fill(mint)
                cell.font = font(teal, True, 10)
        ws.cell(i, 7).fill = fill(mint if r["selected"] else light)
    if results:
        ws.auto_filter.ref = f"A5:AH{ws.max_row}"
    ws.freeze_panes = "H6"


def hc_sheet(ws, results):
    widths = (
        [13, 11, 10, 11, 12, 12, 16]
        + [14] * 10
        + [10]
        + [14] * 5
        + [12, 12, 12, 14, 14, 14, 14, 14, 13, 12, 13, 19, 31, 53, 58, 68, 60, 56]
    )
    base(ws, widths)
    band(ws, 1, hc_title, 17)
    note(
        ws,
        2,
        "The up projection (8,192 × 256) feeds a four-way gated mean. Pitch is the activation row stride. Eighty attention and MLP blocks use 272. The final mixer uses 256. Prior includes existing P0 fusion on the 8060S for M of 1, 2 or 4. Green times show the installed path.",
        17,
        2,
    )
    note(
        ws,
        3,
        "Times average two run medians in µs per layer. Independent includes SiLU and mixing. A fused route must beat two stock controls and independent execution for evicted and hot weights. Blocks with pitch 272 must also pass on distinct weights. Profiling counts come from separate runs. * At least one run used real data.",
        17,
        2,
    )
    n = sum(r["decision"] == "fused" for r in results)
    for i, j, label, c in (
        (1, 7, f"{n} of {len(results)} cases use fused kernels", blue),
        (8, 12, "Evicted    /    one layer", teal),
        (13, 17, "Hot    /    one layer", navy),
        (18, 23, "Rotation    /    distinct layers", teal),
        (24, 28, "Checks across both runs", navy),
        (29, 32, "Dispatches per call    /    five traces", teal),
        (33, len(widths), "Operands, controls, configurations and evidence", navy),
    ):
        group_header(ws, 4, i, j, label, c)
    metrics = ["Stock µs", "Prior µs", "Trial µs", "vs stock", "vs prior"]
    labels = (
        ["ISA", "Mode", "M", "Pitch", "Kernel", "Fused SiLU", "Decision"]
        + metrics * 2
        + ["Layers"]
        + metrics
        + [
            "Rounds",
            "Min wins",
            "Min gain",
            "L2 vs stock",
            "L2 vs FP32",
            "Stock",
            "Prior",
            "Worker",
            "Scratch B",
            "Weights",
            "Activations",
            "Control",
            "Shape key",
            "Independent",
            "Trial config",
            "Confirmations",
            "Rotations",
            "Trace folder",
        ]
    )
    assert len(labels) == len(widths)
    header(ws, 5, labels)
    for i, r in enumerate(results, 6):
        selected = r["decision"] == "fused"
        modes = ["read", "warm"] + (["rotate"] if r["layers"] else [])

        def block(name, r=r):
            return [
                r.get(name + "_" + f)
                for f in (
                    "stock_us",
                    "independent_us",
                    "trial_us",
                    "stock_saved_pct",
                    "independent_saved_pct",
                )
            ]

        values = [
            r["arch"],
            r["mode"],
            r["m"],
            r["stride"],
            r["kernel"],
            "Yes" if r["silu"] else "No",
            "Fused" if selected else "Prior",
            *block("read"),
            *block("warm"),
            r["layers"] or None,
            *block("rotate"),
            r["rounds"],
            min(r[t + "_min_wins"] for t in modes),
            min(r[t + "_min_saved_pct"] for t in modes),
            r["max_rel_l2_stock"],
            r["max_rel_l2_fp32"],
            *(r.get(t + "_dispatches") for t in ("stock", "independent", "worker")),
            r.get("worker_scratch"),
            "Loaded*" if r["weights"] else "Generated",
            "Captured*" if r["actual"] else "Generated",
            r["baseline"],
            r["key"],
            r["prior"],
            r["config"],
            r["evidence"],
            r["rotation_evidence"],
            r.get("trace"),
        ]
        assert len(values) == len(labels)
        record(
            ws,
            i,
            values,
            (11, 12, 16, 17, 22, 23, 26),
            (27, 28),
            (8, 9, 10, 13, 14, 15, 19, 20, 21),
        )
        for j in (8, 13, 19):
            cell = ws.cell(i, j + (2 if selected else 1))
            if cell.value is not None:
                cell.fill = fill(mint)
                cell.font = font(teal, True, 10)
        ws.cell(i, 7).fill = fill(mint if selected else light)
    if results:
        ws.auto_filter.ref = f"A5:{get_column_letter(len(widths))}{ws.max_row}"
    else:
        note(ws, 6, "No HC choices have completed verification.", len(widths))
    ws.freeze_panes = "H6"


def shared_sheet(ws, results):
    metrics = ["Stock µs", "Prior µs", "Trial µs", "vs stock", "vs prior"]
    labels = (
        ["ISA", "TP", "M", "SiLU", "Up N", "Down K", "Trial stages", "Decision"]
        + metrics * 3
        + [
            "Rounds",
            "Min wins",
            "Min gain",
            "Max drift",
            "Trial L2",
            "Worker L2",
            "Stock",
            "Prior",
            "Worker",
            "Stock",
            "Prior",
            "Worker",
            "Weights",
            "Activations",
            "Up shape key",
            "Trial config",
            "Independent",
            "Results CSV",
            "Profiler CSV",
            "Kernel",
            "Policy",
        ]
    )
    widths = (
        [13, 8, 8, 15, 10, 10, 17, 17]
        + [13] * 15
        + [12] * 12
        + [17, 16, 35, 80, 70, 54, 54, 18, 17]
    )
    assert len(widths) == len(labels)
    base(ws, widths)
    band(ws, 1, shared_title, 18)
    note(
        ws,
        2,
        "Each Qwen4 shared expert has an intermediate width of 512 or a rank-local width of 256 after TP2 sharding. Up includes the gate and up matmul, SwiGLU and a separate scalar sigmoid gate. Down projects back to 2,048 and scales the result. Routed experts stay separate.",
        18,
        2,
    )
    note(
        ws,
        3,
        "Mean of two run medians in µs per layer. Prior uses individually tuned calls. A trial must pass against two stock controls and prior in all three conditions. Auto prefers a validated ordered reduction. Throughput can select an alternative reduction. Launches and waves come from separate five-replay traces. Timings exclude communication and overlap.",
        18,
        2,
    )
    n = sum(r["policy"] == "auto" for r in results)
    total = len({(r["key"], r["activation_mode"]) for r in results})
    for i, j, label, c in (
        (1, 8, f"{n} of {total} shape and SiLU cases use fusion by default", blue),
        (9, 13, "Rotation    /    40 distinct layers", teal),
        (14, 18, "Evicted    /    one layer", navy),
        (19, 23, "Hot    /    one layer", teal),
        (24, 29, "Checks across both runs", navy),
        (30, 32, "Dispatches per expert", teal),
        (33, 35, "Waves per expert", navy),
        (36, 42, "Operands, control choices and evidence", teal),
        (43, 44, "Selection", navy),
    ):
        group_header(ws, 4, i, j, label, c)
    header(ws, 5, labels)
    phases = ("rotate", "read", "warm")
    for i, r in enumerate(results, 6):
        selected = r["status"] == "selected"
        tp = int(r["tp"])
        stages = " + ".join(k for k in ("up", "down") if r[k] == "True")
        values = [
            r["arch"],
            tp,
            int(r["m"]),
            r["activation_mode"],
            1024 // tp,
            512 // tp,
            stages,
            "Alternate"
            if r["policy"] == "throughput"
            else "Fused"
            if selected
            else "Declined",
        ]
        for name in phases:
            values.extend(
                float(r[f"{name}_{col}"])
                for col in (
                    "stock_us",
                    "independent_us",
                    "trial_us",
                    "stock_saved_pct",
                    "independent_saved_pct",
                )
            )
        values.extend(
            [
                int(r["rounds"]),
                min(int(r[q + "_min_wins"]) for q in phases),
                min(float(r[q + "_min_gain_pct"]) for q in phases),
                max(float(r[q + "_drift_pct"]) for q in phases),
                float(r["max_l2"]),
                r.get("worker_max_l2"),
                *[
                    r.get(f"{v}_{k}")
                    for k in ("dispatches", "waves")
                    for v in ("stock", "independent", "worker")
                ],
                "Checkpoint*" if r["weights"] == "True" else "Generated",
                "Captured*" if r["actual"] == "True" else "Generated",
                r["key"],
                r["spec"],
                r["prior"],
                r["path"],
                r.get("trace"),
                r["kernel_family"],
                r["policy"],
            ]
        )
        assert len(values) == len(labels)
        record(ws, i, values, (12, 13, 17, 18, 22, 23, 26, 27), (28, 29))
        for j in (9, 14, 19):
            cell = ws.cell(i, j + (2 if selected else 1))
            cell.fill = fill(mint if r["policy"] == "auto" else light)
            cell.font = font(teal, True, 10)
        ws.cell(i, 8).fill = fill(mint if r["policy"] == "auto" else light)
    if results:
        ws.auto_filter.ref = f"A5:{get_column_letter(len(widths))}{ws.max_row}"
        note(
            ws,
            ws.max_row + 2,
            "* One run used checkpoint weights or captured inputs. Its matching run used generated operands. Rank-local TP2 measurements on the 8060S use a single GPU. HIP rounds SiLU to BF16 before multiplication. Compiled native SiLU keeps the intermediate in FP32.",
            18,
            2,
        )
    else:
        note(ws, 6, "No shared expert choices have completed verification.", 18)
    ws.freeze_panes = "I6"


def serving(ws, path):
    base(ws, [14, 11, 11, 16, 16, 13, 15, 15, 13, 13, 13, 14])
    band(ws, 1, "Qwen4    /    local serving smoke test", 12)
    note(
        ws,
        2,
        "Radeon 8060S · Qwen4-35B-A3B-NVFP4 · Octave K3V3 compact · default vLLM graphs · fixed seeded prompts · identical existing P0 optimizations on both sides",
        12,
        2,
    )
    if not path or not path.is_file():
        note(ws, 4, "No server measurements in this preview.", 12)
        return
    header(
        ws,
        4,
        [
            "Input tokens",
            "Batch",
            "Pairs",
            "Stock TTFT ms",
            "FlyDSL TTFT ms",
            "TTFT saved",
            "Stock tok/s",
            "FlyDSL tok/s",
            "Speed gain",
            "First IDs match",
            "Exact outputs",
            "Sequences",
        ],
    )
    with path.open() as f:
        rows = list(csv.DictReader(f))
    for i, r in enumerate(rows, 5):
        record(
            ws,
            i,
            [
                num(r[key])
                for key in (
                    "tokens",
                    "batch",
                    "pairs",
                    "stock_ttft",
                    "fly_ttft",
                    "ttft_saved_pct",
                    "stock_tps",
                    "fly_tps",
                    "tps_gain_pct",
                    "first_token_matches",
                    "matches",
                    "sequences",
                )
            ],
            (6, 9),
        )
    note(
        ws,
        len(rows) + 6,
        "Tok/s is steady per-sequence decode speed. TTFT includes HTTP streaming to the first token. The smoke test can reveal integration regressions. Small differences are sensitive to dispatch jitter and clock drift.",
        12,
        2,
    )
    ws.freeze_panes = "C5"


def replay_sheet(ws, rows):
    widths = [
        13,
        8,
        9,
        15,
        11,
        11,
        13,
        15,
        13,
        12,
        13,
        11,
        13,
        15,
        12,
        11,
        13,
        13,
        13,
        14,
        14,
        15,
        15,
        37,
    ]
    base(ws, widths)
    band(ws, 1, replay_title, len(widths))
    note(
        ws,
        2,
        "One replay runs 120 distinct weights. Each of 30 GDN and 10 QSA blocks has two input projections and one output projection. TP2 uses local rank dimensions. Attention, communication, the LM head and generation are excluded.",
        len(widths),
        2,
    )
    note(
        ws,
        3,
        "Times average two runs of 120 permutations each. Discrete results use one run per card. Checkpoint means Qwen4 TP1 weights and captured activations. Other rows use generated BF16 inputs. A small difference can be within stock variability.",
        len(widths),
        2,
    )
    for lo, hi, text, color in [
        (1, 6, "Workload and paired layers", teal),
        (7, 9, "Time per replay (ms)", blue),
        (10, 12, "Versus stock vLLM", teal),
        (13, 15, "Versus separate calls", blue),
        (16, 18, "Checks", teal),
        (19, 24, "Cold input reads and WMMA reference", blue),
    ]:
        group_header(ws, 4, lo, hi, text, color)
    header(
        ws,
        5,
        [
            "GPU",
            "TP",
            "Rows M",
            "Operands",
            "GDN",
            "QSA",
            "Stock",
            "Separate",
            "Worker",
            "Saved",
            "Weakest",
            "Min wins",
            "Saved",
            "Weakest",
            "Min wins",
            "Rounds",
            "Stock drift",
            "Max L2",
            "Limit",
            "Read GB/s",
            "TFLOP/s",
            "Stock share",
            "Worker share",
            "Source file",
        ],
    )
    for i, r in enumerate(rows, 6):
        separate = bool(r["gdn_paired"] or r["qsa_paired"])
        record(
            ws,
            i,
            [
                r["arch"],
                r["tp"],
                r["m"],
                r["operands"],
                r["gdn_paired"],
                r["qsa_paired"],
                *[r[key + "_us"] / 1000 for key in ("stock", "independent", "worker")],
                *[
                    r["stock_" + suf]
                    for suf in ("saved_pct", "min_saved_pct", "min_wins")
                ],
                *[
                    r["independent_" + suf] if separate else None
                    for suf in ("saved_pct", "min_saved_pct", "min_wins")
                ],
                r["rounds_per_run"],
                r["max_aa_drift_pct"],
                r["max_relative_l2"],
                r["ideal_limit"],
                r["worker_gbs"],
                r["worker_tflops"],
                r["stock_reference_pct"],
                r["reference_pct"],
                r["source"],
            ],
            percent=(10, 11, 13, 14, 17, 22, 23),
            error=(18,),
        )
        for col in (7, 8, 9):
            ws.cell(i, col).number_format = "0.000"
    if rows:
        ws.auto_filter.ref = "A5:X" + str(len(rows) + 5)
        for c in ("J", "M"):
            highlight(ws, c, 6, 5 + len(rows))
    else:
        note(ws, 6, "No validated 120-weight replay is available.", len(widths))
    ws.freeze_panes = "D6"


def quality_sheet(ws, rows):
    widths = [25, 16, 11, 11, 13, 13, 14, 14, 13, 13, 13, 14, 14, 14, 13, 13, 14]
    base(ws, widths)
    band(ws, 1, quality_title, len(widths))
    note(
        ws,
        2,
        "Qwen4 on gfx1151. Every step uses the same previous tokens and compares all vocabulary scores with stock. Text uses source and documentation excerpts. Piece uses a 16-token prefill. IDs uses synthetic prompts. IDs first is a subset.",
        len(widths),
        2,
    )
    note(
        ws,
        3,
        "A positive change in mean negative log likelihood (NLL) means lower probability for the supplied continuation. This limited check cannot measure general model quality. High confidence means the stock top token had at least 90% probability.",
        len(widths),
        2,
    )
    group_header(ws, 4, 1, 8, "Fixed prefixes and top token", teal)
    group_header(ws, 4, 9, 11, "NLL per token", blue)
    group_header(ws, 4, 12, 17, "Distribution differences", teal)
    header(
        ws,
        5,
        [
            "Worker",
            "Suite",
            "Tokens",
            "Matches",
            "Agreement",
            "Stock ties",
            "Confident",
            "Confident misses",
            "Stock",
            "Tested",
            "Change",
            "Mean KL",
            "Max KL",
            "Mean TV",
            "Mean regret",
            "Max regret",
            "Max L2",
        ],
    )
    labels = {
        "teacher_aa": "Repeat stock",
        "stock_b8_to_b1": "Stock B8 to B1",
        "teacher_separate": "Pilot separate",
        "teacher_pair": "Pilot with pairing",
        "teacher_final": "Final worker",
    }
    for i, r in enumerate(rows, 6):
        record(
            ws,
            i,
            [
                labels.get(r["test"], r["test"]),
                r["suite"].replace("_", " "),
                *[
                    num(r[k])
                    for k in (
                        "positions",
                        "matches",
                        "agreement_pct",
                        "tied_stock",
                        "high_confidence_stock",
                        "mismatches_high_confidence",
                        "stock_nll",
                        "test_nll",
                        "delta_nll",
                        "mean_kl",
                        "max_kl",
                        "mean_tv",
                        "mean_top_regret",
                        "max_top_regret",
                        "max_relative_l2",
                    )
                ],
            ],
            percent=(5,),
            error=(12, 13, 14, 15, 16, 17),
        )
        for col in (9, 10, 11):
            ws.cell(i, col).number_format = "0.00000;[Red](0.00000);0.00000"
    if rows:
        ws.auto_filter.ref = "A5:Q" + str(len(rows) + 5)
    else:
        note(ws, 6, "No whole-vocabulary comparisons are available.", len(widths))
    ws.freeze_panes = "C6"


def signature(ws):
    return hashlib.sha256(
        repr(
            [(c.coordinate, c.value) for row in ws for c in row if c.value is not None]
        ).encode()
    ).digest()


def update(path, rows, server, *, reviews=None, tp=None, pairs=None):
    if reviews is None:
        reviews = coverage.collect(rows, strict=path.resolve() == original.resolve())
    if tp is None:
        tp = coverage.tp_results(
            root, rows, strict=path.resolve() == original.resolve()
        )
    if pairs is None:
        pairs = coverage.pair_results(root)
    strict = path.resolve() == original.resolve()
    replays = replay_evidence.load(root, pairs, strict)
    quality = replay_evidence.quality(root / "lab1151/runs/teacher_results.csv", strict)
    hc = hc_evidence.load(root, strict)
    studies = shared_policies.load(root, strict)
    hip_rows, native_rows = studies["hip"], studies["compiled"]

    shared = sorted(
        (
            dict(r, activation_mode=mode)
            for mode, rows_for_mode in (("HIP", hip_rows), ("Compiled", native_rows))
            for r in rows_for_mode
        ),
        key=lambda r: (r["arch"], int(r["tp"]), int(r["m"]), r["activation_mode"]),
    )
    wb = load_workbook(original)
    for name in owned:
        if name in wb:
            if wb[name]["A1"].value not in (
                "RDNA    /    BF16 linear performance",
                "Active routes    /    per-call timings and exact selector entries",
                "Device calibration    /    sustained independent microbenchmarks",
                "Qwen4    /    local serving smoke test",
                shape_title,
                tp_title,
                pair_title,
                hc_title,
                shared_title,
                replay_title,
                quality_title,
            ):
                raise ValueError(f"Sheet {name} belongs to user")
            del wb[name]
    existing = {s.title: signature(s) for s in wb}
    for i, name in enumerate(owned):
        wb.create_sheet(name, i)
    reviewed = {coverage.signature(r) for r in reviews if r["decision"] != "pending"}
    home(wb["Tuning"], rows, reviewed)
    routes(wb["Active routes"], rows)
    shape_sheet(wb["Shape coverage"], reviews)
    tp_sheet(wb["TP2 heads"], tp)
    pair_sheet(wb["Dual outputs"], pairs)
    replay_sheet(wb["Replays"], replays)
    quality_sheet(wb["Accuracy"], quality)
    hc_sheet(wb["HC fusion"], hc)
    shared_sheet(wb["Shared expert"], shared)
    limits(wb["Device calibration"])
    serving(wb["Serving"], server)
    wb.active = 0
    for s in wb:
        s.sheet_view.tabSelected = s.title == owned[0]
    with tempfile.TemporaryDirectory(dir=path.parent) as d:
        name = Path(d) / "checked.xlsx"
        wb.save(name)
        copy = load_workbook(name)
        assert all(signature(copy[k]) == sig for k, sig in existing.items())
        assert copy[owned[1]].max_row == len(rows) + 3
        assert copy[owned[0]]["A3"].hyperlink.location == "'Active routes'!A1"
        assert copy["Tuning"]["K3"].hyperlink.location == "'Shape coverage'!A1"
        assert copy["Tuning"]["L3"].hyperlink.location == "'TP2 heads'!A1"
        assert copy["Tuning"]["K11"].hyperlink.location == "'Dual outputs'!A1"
        assert {
            c.value for (c,) in copy["Shape coverage"].iter_rows(min_row=6, max_col=1)
        } == {int(s["id"]) for s in shapes}
        assert copy["Tuning"]["K9"].hyperlink.location == "'HC fusion'!A1"
        assert copy["Tuning"]["K10"].hyperlink.location == "'Shared expert'!A1"
        assert copy["Shared expert"].max_row == (7 + len(shared) if shared else 6)
        assert all(
            copy["Shared expert"].cell(i, 38).value == r["key"]
            and copy["Shared expert"].cell(i, 4).value == r["activation_mode"]
            for i, r in enumerate(shared, 6)
        )
        assert copy["HC fusion"].max_row == max(6, 5 + len(hc))
        assert all(
            copy["HC fusion"].cell(i, 36).value == r["key"] for i, r in enumerate(hc, 6)
        )
        assert copy["Replays"].max_row == max(6, 5 + len(replays))
        assert copy["Accuracy"].max_row == max(6, 5 + len(quality))
        assert copy["Tuning"]["L12"].hyperlink.location == "'Accuracy'!A1"
        assert copy["TP2 heads"].max_row == max(6, 5 + len(tp))
        assert copy["Dual outputs"].max_row == max(6, 5 + len(pairs))
        assert all(
            copy["Dual outputs"].cell(i, 31).value == r["key"]
            for i, r in enumerate(pairs, 6)
        )
        assert all(
            cell.value == record["key"]
            for (cell,), record in zip(
                copy[owned[1]].iter_rows(min_row=4, min_col=31, max_col=31),
                rows,
                strict=True,
            )
        )
        os.replace(name, path)
    if strict:
        replay_evidence.write(root / "projection_replays.csv", replays)
        hc_evidence.write(root / "hc_gated/results.csv", hc)
        shared_policies.publish(studies, root)
    print(path, len(rows), len(existing), "original sheets verified")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--preview", type=Path)
    p.add_argument(
        "--coverage",
        type=Path,
        help="Write exact reviewed cases, including fallback decisions",
    )
    p.add_argument("--serving", type=Path, default=root / "lab1151/runs/serving.csv")
    args = p.parse_args()
    strict = args.preview is None
    if not strict and args.preview.resolve() == original.resolve():
        p.error("Use a separate workbook path for a preview")
    target = args.preview or original
    out = args.coverage or (root / "coverage.csv" if strict else None)
    if out and out.resolve() in (
        original.resolve(),
        target.resolve(),
        (root / "routes.csv").resolve(),
    ):
        p.error("Use a separate coverage CSV path")
    rows = export(
        root / "routes.csv" if strict else None, [arch[3:] for arch in archs], strict
    )
    reviews = coverage.collect(rows, strict=strict)
    tp = coverage.tp_results(root, rows, strict=strict)
    update(target, rows, args.serving, reviews=reviews, tp=tp)
    if out:
        coverage.write_csv(out, reviews)
        print(out, len(reviews), "reviewed cases")
