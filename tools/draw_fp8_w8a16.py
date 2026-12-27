"""Render the register, packed byte and dispatch traces for ordinary FP8."""

import json
from pathlib import Path

from draw_divide_comparison import COLORS, Figure

ROOT = Path("01-gpu-programming/14-quantized-matmul/fp8/rdna3/w8a16")
BLUE, GREEN, GOLD, VIOLET = COLORS


def register_trace():
    fig = Figure(402, "One wave computes C[0, 1]")
    fig.text(
        32,
        68,
        "Block (0, 0)    •    K = 64    •    first K16 step    •    lane 1 stores the first result in column 1",
    )
    for x, title, color, name, vals in [
        (32, "BF16 row A[0]", BLUE, "element", ["2", "−1", "0", "0"]),
        (334, "FP8 row B[1]", GOLD, "byte", ["3C", "C0", "42", "43"]),
        (636, "Decoded B[1]", GREEN, "K", ["1.5", "−2", "2.5", "2.75"]),
    ]:
        fig.text(x, 118, title, 21)
        for i, value in enumerate(vals):
            fig.cell(x + i * 68, 162, value, color, 68)
            pos = i + (64 if name == "byte" else 0)
            fig.text(x + i * 68 + 11, 220, str(pos), 17)
        fig.text(x, 249, name + (" offset" if name != "K" else " position"), 16)
    fig.cell(32, 303, "FP32     2 × 1.5 + (−1) × (−2) = 5", VIOLET, 373)
    fig.cell(414, 303, "Scale once     5 × 0.5", GOLD, 235)
    fig.cell(658, 303, "BF16     C[0, 1] = 2.5", GREEN, 270)
    fig.text(32, 363, "The other 62 activation values in row 0 are zero.", 17)
    fig.save(ROOT / "01-register-decode/registers")


def packed_trace():
    fig = Figure(488, "Four E4M3FN bytes become two BF16 pairs")
    fig.text(
        32,
        69,
        "B[1, 0:4]    •    increasing K from left to right    •    hexadecimal bytes",
    )
    labels = [
        ("Source offset", ["64", "65", "66", "67"], BLUE),
        ("Checkpoint code", ["3C", "C0", "42", "43"], GOLD),
        ("High byte", ["3F", "C0", "40", "40"], GREEN),
        ("Low byte", ["C0", "00", "20", "30"], GREEN),
        ("BF16 bits", ["3FC0", "C000", "4020", "4030"], VIOLET),
    ]
    for i, (title, cells, color) in enumerate(labels):
        y = 118 + i * 48
        fig.text(32, y + 9, title, 19)
        for j, cell in enumerate(cells):
            fig.cell(232 + j * 174, y, cell, color, 174)
    fig.text(32, 382, "Register order", 19)
    fig.cell(232, 374, "0xC0003FC0     (1.5, −2)", BLUE, 348)
    fig.cell(580, 374, "0x40304020     (2.5, 2.75)", BLUE, 348)
    fig.text(32, 442, "The lower 16 bits in each pair hold the earlier K position.", 18)
    fig.save(ROOT / "02-packed-decode/pairs")


def copy_trace():
    fig = Figure(538, "Thread 4 stages B for two WMMA lanes")
    fig.text(
        32,
        66,
        "short     •     block (0, 0)     •     one wave     •     first copy of each row     •     K = 64",
    )
    fig.text(32, 119, "K positions")
    fig.text(32, 163, "A row 0")
    fig.text(32, 211, "B row 1")
    for j in range(8):
        x = 160 + 96 * j
        fig.text(x + 9, 119, f"{8 * j} – {8 * j + 7}", 17)
        fig.cell(x, 153, f"T{j}", GOLD if j == 4 else BLUE, 96)
    for j in range(4):
        fig.cell(160 + 192 * j, 201, f"T{4 + j}", GOLD if j == 0 else BLUE, 192)
    fig.text(
        32,
        267,
        "Each load moves 128 bits. Thread 4 takes eight BF16 values from A and sixteen FP8 bytes from B.",
        17,
    )
    fig.text(32, 326, "B in registers")
    fig.cell(188, 315, "Bytes 64 – 79", GOLD, 224)
    fig.cell(419, 315, "Decode K 0 – 7", GREEN, 252)
    fig.cell(678, 315, "Decode K 8 – 15", GREEN, 250)
    fig.text(32, 377, "B in LDS")
    fig.cell(188, 366, "BF16 offsets", BLUE, 224)
    fig.cell(419, 366, "72 – 79", GREEN, 252)
    fig.cell(678, 366, "80 – 87", GREEN, 250)
    fig.text(
        32,
        430,
        "After the barrier, lanes 1 and 17 both read these sixteen values for column 1.",
    )
    fig.cell(32, 468, "Lane 1     even rows of C, including C[0, 1]", VIOLET, 449)
    fig.cell(484, 468, "Lane 17     odd rows of C, including C[1, 1]", VIOLET, 444)
    fig.save(ROOT / "03-dispatch/copies")


def dispatch_trace():
    fig = Figure(462, "One output, different owners of the K work")
    fig.text(
        32,
        69,
        "M = 17, N = 64, K = 64     •     short     •     block (0, 0)     •     one wave",
    )
    fig.text(32, 124, "K positions", 18)
    for i in range(4):
        fig.cell(212 + 178 * i, 111, f"{i * 16} – {i * 16 + 15}", BLUE, 178)
    fig.text(32, 177, "C[0, 1]", 18)
    fig.cell(212, 165, "One FP32 sum      5 + 0 + 0 + 0", VIOLET, 414)
    fig.cell(632, 165, "Scale × 0.5      store 2.5", GREEN, 292)
    fig.text(
        32,
        246,
        "M = 32, N = 256, K = 1024     •     split32     •     block (0, 0)     •     four waves",
    )
    for i, color in enumerate([BLUE, GOLD, VIOLET, GREEN]):
        x = 32 + i * 224
        fig.cell(x, 282, f"Part {i}     wave {i}", color, 224)
        fig.cell(x, 329, f"K128 panels {i} and {i + 4}", color, 224)
    fig.text(
        32,
        407,
        "Four FP32 partial sums per output meet in LDS. Part 0 reduces, scales and stores once.",
        18,
    )
    fig.save(ROOT / "03-dispatch/ownership")


def layout_trace():
    fig = Figure(454, "Two permutations keep the math unchanged")
    fig.text(
        32,
        71,
        "Inside one split32 panel     •     LDS row 1     •     first eight vectors of eight BF16 values",
    )
    for x, v in enumerate(range(8)):
        fig.cell(238 + x * 86, 113, str(v), BLUE, 86)
        fig.cell(238 + x * 86, 164, str(v ^ 1), GOLD, 86)
    fig.text(32, 124, "Logical vector p")
    fig.text(32, 175, "Physical p XOR 1")
    fig.text(
        32,
        231,
        "Vector 0 starts at element 1 × 128 + 1 × 8 = 136 in this part’s A panel.",
        17,
    )
    fig.text(
        32,
        288,
        "Across blocks     •     M = 512, N = 14336, K = 5120     •     tall     •     group = 2",
    )
    for i in range(4):
        fig.cell(32 + 224 * i, 333, f"Block x = {i}", [GREEN, VIOLET][i // 2], 224)
        fig.text(42 + 224 * i, 395, f"M tile {i % 2}, N tile {i // 2}", 18)
    fig.save(ROOT / "03-dispatch/layouts")


def resident_comparison():
    results = Path(__file__).resolve().parents[1] / "lessons" / ROOT / "results"
    ratios = {}
    for name in ("gfx1151.json", "gfx1151-intermediate.json"):
        for row in json.loads((results / name).read_text())["cases"]:
            ratios[row["projection"], row["m"]] = row["resident_over_fused"]
    rows = sorted({m for _, m in ratios})
    fig = Figure(618, "Resident BF16 time divided by fused FP8 time")
    fig.text(
        32,
        69,
        "Radeon 8060S    •    paired median per projection    •    higher favors FP8",
    )
    for y, panel in ((123, rows[:9]), (331, rows[9:])):
        fig.text(32, y, "Rows M", 19)
        for j, m in enumerate(panel):
            x = 136 + j * 88
            fig.text(x + 14, y, str(m), 19)
            for i, key in enumerate(("out", "qkv", "qkvz")):
                stat = ratios[key, m]
                value = stat["paired_median"]
                color = GREEN if stat["win"] else GOLD if value < 1 else BLUE
                if j == 0:
                    fig.text(32, y + 46 + i * 47, key.upper(), 18)
                # Preserve the sign of a near-tie such as QKV at M = 192.
                digits = 3 if round(value, 2) == 1 else 2
                fig.cell(x, y + 35 + i * 47, f"{value:.{digits}f}×", color, 88)
    fig.cell(32, 545, "FP8 passed the win rule", GREEN, 281)
    fig.cell(320, 545, "Above 1×, inconclusive", BLUE, 273)
    fig.cell(600, 545, "Paired median below 1×", GOLD, 327)
    fig.save(ROOT / "results/resident")


def format_traces():
    root = ROOT.parent / "format"
    fig = Figure(385, "The smallest positive E4M3FN value")
    fig.text(
        32,
        67,
        "B[0, 1]    •    block 0, thread 0    •    byte offset 1    •    sign, exponent and fraction",
    )
    rows = [
        ("E4M3FN    0x01", "0000", "001", "2⁻⁹"),
        ("FP16          0x0080", "00000", "0010000000", "2⁻¹⁷"),
        ("BF16          0x3B00", "01110110", "0000000", "2⁻⁹"),
    ]
    for i, (label, exponent, fraction, value) in enumerate(rows):
        y = 124 + i * 70
        fig.text(32, y + 10, label, 19)
        for x, w, field, color in [
            (270, 64, "0", BLUE),
            (334, 194, exponent, GOLD),
            (528, 231, fraction, GREEN),
            (759, 160, value, VIOLET),
        ]:
            fig.cell(x, y, field, color, w)
    for x, field in [
        (280, "Sign"),
        (344, "Exponent"),
        (538, "Fraction"),
        (769, "Value"),
    ]:
        fig.text(x, 98, field, 16)
    fig.text(
        32,
        338,
        "Multiply by 256 in FP32. The BF16 store for this element begins at byte offset 2.",
    )
    fig.save(root / "01-half-bridge/bridge")
    fig = Figure(446, "A half wave moves a 4 × 64 panel")
    fig.text(
        32,
        67,
        "B[12, 192]    •    block 0, threads 16–31    •    K = 64–127    •    offsets in bytes",
    )
    for x, field in [
        (32, "Row"),
        (109, "Input bytes"),
        (302, "Threads and their 16-byte slices"),
        (754, "Packed bytes"),
    ]:
        fig.text(x, 113, field, 17)
    for i in range(4):
        y = 146 + i * 50
        fig.text(32, y + 10, str(i))
        fig.cell(100, y, f"{192 * i + 64} – {192 * i + 127}", BLUE, 184)
        for j in range(4):
            fig.cell(
                296 + 110 * j,
                y,
                f"T{16 + 4 * i + j}",
                GOLD if (i, j) == (1, 1) else GREEN,
                110,
            )
        fig.cell(748, y, f"{256 + i * 64} – {319 + i * 64}", VIOLET, 178)
    fig.text(
        32,
        372,
        "Thread 21 copies B[1, 80:96] from bytes 272–287 to packed bytes 336–351.",
    )
    fig.text(32, 403, "At both starting offsets, the E4M3FN code is 0x10.")
    fig.save(root / "02-repack-panels/panel")


if __name__ == "__main__":
    format_traces()
    register_trace()
    packed_trace()
    copy_trace()
    dispatch_trace()
    layout_trace()
    resident_comparison()
