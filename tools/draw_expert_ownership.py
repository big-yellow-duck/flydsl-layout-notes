"""Regenerate the expert ownership walkthroughs with Pillow."""

import csv
from collections import Counter
from pathlib import Path

from draw_lesson_visuals import BLUE, GOLD, PURPLE, TEAL, Diagram

ROOT = "01-gpu-programming/15-bf16-moe/expert-ownership"
FIGURES = [
    (
        "01-expert-wmma",
        "One wave gathers the routes for expert 0",
        ("Six route IDs", "0  1  2  3  4  5"),
        ("Expert 0", "Keep 0, 3, 4"),
        ("WMMA tile", "3 valid rows of 16"),
        "Route 3 selects token 1, slot 1. Its gate/up result is stored for the down launch.",
    ),
    (
        "02-register-weights",
        "Two lanes stage one token row while weights go to registers",
        ("Lane 6", "Row 3, K = 0 to 7"),
        ("Lane 7", "Row 3, K = 8 to 15"),
        ("A tile in LDS", "One complete row"),
        "Each lane copies eight BF16 values. The WMMA copy plan reads both halves of the row.",
    ),
    (
        "03-fused-expert",
        "One workgroup keeps all 512 intermediate channels",
        ("Gate and up", "32 tiles of 16 columns"),
        ("SwiGLU in LDS", "16 x 512 BF16"),
        ("Down", "128 output tiles"),
        "The barrier follows the last activation tile. Every down tile can then read all 512 columns.",
    ),
    (
        "04-register-gather",
        "Two lanes gather the same 16 values for WMMA",
        ("Compact row 3", "One selected token"),
        ("Lane 3", "K = 0 to 15"),
        ("Lane 19", "K = 0 to 15"),
        "On gfx11 both wave halves need this input row. The aligned path skips the A tile in LDS.",
    ),
]


def column_waves():
    d = Diagram(342, "Four waves cover all 128 down columns in two passes")
    d.text(32, 68, "Each cell is one 16-column WMMA tile. Column 83 belongs to tile 5.")
    for wave, color in enumerate([BLUE, GOLD, TEAL, PURPLE]):
        x = 140 + 200 * wave
        d.text(x + 50, 112, f"Wave {wave}", 20)
        for group in range(2):
            tile = 4 * group + wave
            lo = 16 * tile
            y = 150 + 60 * group
            d.cell(x, y, f"{tile}     [{lo}–{lo + 15}]", color, 188)
    for group in range(2):
        d.text(32, 158 + group * 60, f"Group {group}", 19)
    d.text(
        32,
        283,
        "Group 1, wave 1 reads the shared activation and writes 5.28125 for route 3 at channel 83.",
    )
    d.save(f"{ROOT}/05-column-waves/ownership")


def clamped_gather():
    d = Diagram(370, "Repeat a valid load and keep the store mask")
    d.text(
        32,
        67,
        "Expert 0 has three routes. Lanes 3 and 19 request row 3, the first padding row.",
    )
    for i, name in enumerate(["A row", "Source row", "Route", "Token", "Store row"]):
        x = 32 + 183 * i
        d.text(x, 111, name, 19)
        for row in range(4):
            source = min(row, 2)
            values = [
                row,
                source,
                [0, 3, 4][source],
                [0, 1, 2][source],
                row if row < 3 else "Skip",
            ]
            d.cell(
                x,
                145 + row * 47,
                values[i],
                GOLD if row == 3 else [BLUE, TEAL, PURPLE][row],
                166,
            )
    d.save(f"{ROOT}/06-clamped-gather/ownership")


def route_ranks():
    d = Diagram(360, "Each stripe keeps every other 16-row batch")
    d.text(
        32,
        68,
        "Expert 0 in the first window of the 67-token example. Ranks start at zero.",
    )
    for i, title in enumerate(["Match ranks", "Stripe", "Local rows", "Example"]):
        d.text([32, 239, 376, 586][i], 112, title, 20)
    examples = [
        "Route 0 at row 0",
        "Route 26 at row 1",
        "Route 50 at row 17",
        "Route 74 at row 17",
    ]
    for batch, example in enumerate(examples):
        y = 150 + 47 * batch
        color = TEAL if batch % 2 else BLUE
        rank = batch * 16
        local = batch // 2 * 16
        d.cell(32, y, f"{rank}–{rank + 15}", color, 200)
        d.cell(239, y, batch % 2, color, 130)
        d.cell(376, y, f"{local}–{local + 15}", color, 203)
        d.cell(586, y, example, color, 340)
    d.save(f"{ROOT}/07-route-ranks/ownership")


def counted_decode():
    d = Diagram(437, "Each workgroup takes every fourth live batch")
    d.text(
        32,
        68,
        "With 16 rows per batch, the expert counts [128, 16, 48, 64] give 8, 1, 3 and 4 batches.",
    )
    colors = [BLUE, TEAL, GOLD, PURPLE]
    jobs = [0] * 8 + [1] + [2] * 3 + [3] * 4
    for turn in range(4):
        x = 166 + turn * 192
        d.text(x + 48, 113, f"Pass {turn + 1}", 19)
        for worker in range(4):
            task = worker + 4 * turn
            expert = jobs[task]
            y = 150 + 50 * worker
            if turn == 0:
                d.text(32, y + 10, f"Worker {worker}", 19)
            d.cell(x, y, f"Task {task}    E{expert}", colors[expert], 185)
    d.text(
        32,
        370,
        "Worker 2 reaches task 10 on its third pass. Expert 2 starts at task 9.",
    )
    d.text(
        32,
        401,
        "Its second batch starts with route 160, which writes output[160, 83] = 1.4609375.",
    )
    d.save(f"{ROOT}/08-counted-decode/ownership")


def batch_distribution():
    source = (
        Path(__file__).resolve().parents[1]
        / "experiments/bf16-expert-ownership/08-counted-decode/results/histogram.csv"
    )
    bins = Counter()
    two_pass = 0
    with source.open() as f:
        for row in csv.DictReader(f):
            if row["m"] == "64":
                live, workers, calls = (
                    int(row[k]) for k in ("batches", "workers", "calls")
                )
                assert 41 <= live <= 208
                bins[(live - 41) // 4] += calls
                if workers < live:
                    two_pass += calls
    total = sum(bins.values())
    assert (two_pass, total) == (40053, 44520)

    d = Diagram(437, "How many live batches did a 64-token step need per layer?")
    d.text(
        32,
        65,
        f"The first queue had {total:,} layer calls at M = 64. Each bar spans four batch counts.",
    )
    for pct in (0, 4, 8, 12, 16):
        y = 334 - 13 * pct
        d.text(22, y - 10, f"{pct}%", 16)
        d.box(76, y, 840, 0, "#8294aa")
    for n in (40, 60, 80, 100, 120, 140, 160, 184, 208):
        d.text(76 + (n - 40) * 5 - 12, 346, n, 16)
    for i, n in bins.items():
        height = 1300 * n / total
        color = "#118477" if 25 <= i < 36 else "#4979b4"
        d.box(78 + i * 20, 334 - height, 16, height, color)
    d.box(99, 143, 389, 91, "#f8fafc")
    d.text(115, 156, f"{100 * two_pass / total:.1f}% select two passes", 23)
    d.text(115, 197, f"{two_pass:,} calls had 141–184 batches.", 17)
    for x, color, label in (
        (78, "#4979b4", "One pass"),
        (252, "#118477", "Two passes"),
    ):
        d.box(x, 393, 18, 18, color)
        d.text(x + 28, 391, label, 17)
    d.text(580, 391, "Live 16-row batches per layer", 18)
    d.save(f"{ROOT}/08-counted-decode/distribution")


def main():
    counted_decode()
    batch_distribution()
    column_waves()
    clamped_gather()
    route_ranks()
    for folder, title, left, middle, right, note in FIGURES:
        d = Diagram(235, title)
        for i, (card, color) in enumerate(
            zip((left, middle, right), (BLUE, GOLD, TEAL))
        ):
            d.card(30 + 315 * i, 74, 270, *card, color)
        if not folder.startswith(("02", "04")):
            for x in [307, 622]:
                d.arrow(x, 117, x + 30, 117)
        d.text(30, 186, note, 17)
        d.save(f"{ROOT}/{folder}/ownership")


if __name__ == "__main__":
    main()
