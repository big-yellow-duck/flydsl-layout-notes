"""Draw the BF16 MoE lesson examples and replay speedups. Requires Pillow."""

import itertools
import json
from pathlib import Path

from draw_lesson_visuals import BLUE, GOLD, PURPLE, TEAL, Diagram

ROOT = "01-gpu-programming/15-bf16-moe/prefil"


def row_waves():
    d = Diagram(369, "A 64 × 32 down tile uses two columns of four waves")
    d.text(
        32,
        68,
        "Workgroup 4 covers sorted rows 0–63 for expert 0. Each wave computes a 16 × 16 tile.",
    )
    d.text(32, 117, "Sorted rows", 20)
    d.text(277, 117, "Channels 64–79", 20)
    d.text(586, 117, "Channels 80–95", 20)
    for i in range(4):
        y = 156 + 47 * i
        d.cell(32, y, f"{16 * i}–{16 * i + 15}", BLUE, 186)
        d.cell(225, y, f"Wave {i}", TEAL, 305)
        label = f"Wave {i + 4}"
        if i == 3:
            label += "     (row 50, column 83)"
        d.cell(537, y, label, GOLD if i == 3 else PURPLE, 389)
    d.save(f"{ROOT}/01-row-waves/prefill")


def contributions():
    d = Diagram(307, "Store the rounded contribution in two bytes")
    d.text(32, 66, "Route r = sorted_ids[50] belongs to slot 0. Follow channel 83.")
    d.card(32, 112, 256, "Down dot", "7.03125 × 0.75", BLUE)
    d.arrow(297, 154, 337, 154)
    d.card(346, 112, 264, "BF16 buffer", "[r, 83] = 5.28125", GOLD)
    d.arrow(619, 154, 657, 154)
    d.card(666, 112, 261, "FP32 sum", "5.28125 + 0", TEAL)
    d.text(32, 232, "140 routes × 256 channels × 2 bytes = 71,680 bytes")
    d.text(
        32,
        264,
        "The final token row is BF16. The order of the two additions stays the same.",
    )
    d.save(f"{ROOT}/02-bf16-contributions/prefill")


def reuse_rows():
    d = Diagram(350, "Look up a token once and advance the K coordinate")
    d.text(
        32,
        68,
        "Thread 32 makes four eight-value loads per stage. Follow the last of its four rows.",
    )
    d.card(32, 120, 234, "Sorted row 50", "r = sorted_ids[50]", BLUE)
    d.arrow(272, 163, 304, 163)
    d.card(312, 120, 246, "Register 3", "token = r // 2", GOLD)
    d.arrow(565, 163, 602, 163)
    d.box(611, 108, 315, 124, TEAL)
    d.text(625, 122, "Token input columns", 20)
    d.text(625, 164, "Stage 0      0–7", 18)
    d.text(625, 196, "Stage 1      128–135", 18)
    d.text(
        32,
        270,
        "Stage 0 reads the value 2 followed by seven zeros. Stage 1 reads eight zeros.",
    )
    d.text(
        32,
        303,
        "Padding may reuse a route ID. Its input load and output store remain masked.",
    )
    d.save(f"{ROOT}/03-reuse-rows/prefill")


def sorted_weights():
    d = Diagram(407, "Scatter the route ID and coefficient to the same row")
    d.text(
        32,
        67,
        "Route r selects expert 0 in slot 0. Its coefficient is 0.75. The scatter places it at row 50.",
    )
    d.card(32, 115, 253, "Original route r", "weights[r] = 0.75", BLUE)
    d.arrow(297, 157, 358, 157)
    d.card(370, 115, 243, "Sorted row 50", "sorted_ids[50] = r", TEAL)
    d.card(624, 115, 300, "Sorted coefficient", "sorted_weights[50] = 0.75", GOLD)
    d.text(32, 235, "Down reads both values at row 50. Wave 7 owns channel 83.", 19)
    d.card(32, 278, 252, "Down dot", "7.03125", BLUE)
    d.arrow(292, 321, 333, 321)
    d.card(343, 278, 254, "Apply the scale", "7.03125 × 0.75", GOLD)
    d.arrow(606, 321, 651, 321)
    d.card(660, 278, 264, "Restore route r", "[r, 83] = 5.28125", TEAL)
    d.save(f"{ROOT}/04-sorted-weights/prefill")


def tile_dispatch():
    d = Diagram(438, "One worklist assigns each tile to a single projection path")
    d.text(
        32,
        66,
        "70 tokens × 2 slots = 140 routes. Group at most 64 rows of one expert per record.",
    )
    for x, label in [
        (32, "Record"),
        (146, "Expert"),
        (265, "Sorted rows"),
        (450, "Rows"),
        (552, "Projection path"),
    ]:
        d.text(x, 116, label, 19)
    records = [(0, "0–63", 64), (0, "64–69", 6), (1, "70–133", 64), (1, "134–139", 6)]
    for i, (expert, span, rows) in enumerate(records):
        y = 151 + i * 47
        color = TEAL if rows <= 16 else BLUE
        path = (
            f"Fused task {16 * i}   ·   activation in LDS"
            if rows <= 16
            else "Grouped gate/up, then down"
        )
        d.cell(32, y, i, color, 110)
        d.cell(146, y, expert, color, 115)
        d.cell(265, y, span, color, 181)
        d.cell(450, y, rows, color, 98)
        d.cell(552, y, path, color, 378)
    d.text(
        32,
        362,
        "Task 16 processes sorted row 69 at local row 5. Let r = sorted_ids[69].",
    )
    d.text(
        32,
        396,
        "At channel 83, both paths store BF16 contributions. Route r contributes 5.28125.",
    )
    d.save(f"{ROOT}/medium/01-tile-dispatch/prefill")


def valid_routes():
    d = Diagram(
        394, "Use the last expert’s prefix to check whether every slot is valid"
    )
    d.text(
        32,
        66,
        "The worklist counts valid routes on each replay. There are 70 × 2 = 140 possible slots.",
    )
    for i, (prefix, size, action, value, color) in enumerate(
        [
            (70, 70, "Read both slots", "5.28125 + 0", TEAL),
            (69, 69, "Check each ID", "Skip slot 0, sum 0", GOLD),
        ]
    ):
        y = 115 + i * 112
        d.card(
            32,
            y,
            255,
            "Prefix + count",
            f"{prefix} + {size} = {prefix + size} routes",
            BLUE,
        )
        d.arrow(297, y + 43, 331, y + 43)
        d.card(340, y, 261, "Reduction", action, color)
        d.arrow(611, y + 43, 645, y + 43)
        d.card(654, y, 272, "Token 0, channel 83", value, color)
    d.text(
        32,
        346,
        "Both cases have four row tiles. Only the route count distinguishes these paths.",
    )
    d.save(f"{ROOT}/05-valid-routes/prefill")


def repeat_padding():
    d = Diagram(375, "Read a real activation for every row of the tile")
    d.text(
        32,
        66,
        "Down workgroup 5 starts at sorted row 64. Only six of its 64 output rows are valid.",
    )
    for x, label in (
        (37, "Local row"),
        (261, "Sorted input row"),
        (538, "Store at channel 83"),
    ):
        d.text(x, 115, label, 20)
    for i, (row, source, store, color) in enumerate(
        [
            ("0–4", "64–68", "Write 5.28125 for each route", BLUE),
            ("5", "69", "Write 5.28125 for route r", TEAL),
            ("6–63", "69", "Skip these stores", GOLD),
        ]
    ):
        y = 150 + i * 48
        d.cell(32, y, row, color, 183)
        d.cell(224, y, source, color, 250)
        d.cell(483, y, store, color, 442)
    d.text(32, 305, "Thread 144 reads from row 69 for both local rows 18 and 50.")
    d.text(32, 337, "The first eight BF16 values start at element 69 × 64 = 4,416.")
    d.save("experiments/bf16-expert-ownership/04-repeat-padding/prefill")


def grid_stride():
    folder = "experiments/bf16-expert-ownership/04-grid-stride"
    example = Path(__file__).resolve().parents[1] / folder / "example.json"
    row = json.loads(example.read_text())["cases"]["example"]
    d = Diagram(423, "Four workgroups divide 16 expert tiles")
    d.text(
        32,
        68,
        "Each tile has 32 rows. The four experts receive 256, 32, 96 and 128 rows.",
    )
    d.text(135, 119, "One expert per workgroup", 21)
    d.text(643, 119, "Grid stride of four", 21)
    colors = [BLUE, TEAL, GOLD, PURPLE]
    for i, count in enumerate(row["tiles_by_expert"]):
        y = 159 + i * 50
        d.text(32, y + 8, f"WG {i}", 19)
        for t in range(count):
            x = 132 + t * 56
            d.box(x, y, 51, 40, colors[i])
            d.text(x + 13, y + 8, f"E{i}", 18)
        for t, expert in enumerate(row["experts_per_worker"][i]):
            x = 641 + t * 70
            d.box(x, y, 65, 40, colors[expert])
            d.text(x + 19, y + 8, f"E{expert}", 18)
    d.text(
        32,
        371,
        "Worker 0 takes tasks 0, 4, 8 and 12. Each worker completes exactly four tasks.",
        18,
    )
    d.save(f"{folder}/assignment")


def draw_speedups(*, latest=False):
    """Plot the powers of two in one complete two-way replay sweep."""
    folder = "01-gpu-programming/15-bf16-moe/expert-ownership/results"
    source = "dispatch/triton-experts.json" if latest else "dispatch.json"
    path = Path(__file__).resolve().parents[1] / "lessons" / folder / source
    cases = json.loads(path.read_text())["cases"]
    backend = "TritonExperts.apply" if latest else "vLLM Triton"
    d = Diagram(560, f"Qwen4 routed experts · graph speedup over {backend}")
    d.text(
        32,
        65,
        "AMD Radeon 8060S   /   BF16   /   21 paired rounds   /   higher is faster",
        17,
    )
    blue, orange = "#155baa", "#b14719"

    def line(p, q, color, width=1):
        (x, y), (xx, yy) = p, q
        d.draw.line((x * 2, y * 2, xx * 2, yy * 2), fill=color, width=width * 2)
        d.svg.append(
            f'<line x1="{x}" x2="{xx}" y1="{y}" y2="{yy}" stroke="{color}" stroke-width="{width}"/>'
        )

    def marker(x, y, color, square):
        box = ((x - 5) * 2, (y - 5) * 2, (x + 5) * 2, (y + 5) * 2)
        if square:
            d.draw.rectangle(box, fill=color)
            d.svg.append(
                f'<rect x="{x - 5}" y="{y - 5}" width="10" height="10" fill="{color}"/>'
            )
        else:
            d.draw.ellipse(box, fill=color)
            d.svg.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{color}"/>')

    def ordinate(speedup):
        return round(437 - (speedup - 1) * 180)

    for i in range(7):
        tick = 1 + i * 0.25
        y = ordinate(tick)
        line((88, y), (930, y), "#bdcad9" if i else "#576779", 1 if i else 2)
        d.text(20, y - 10, f"{tick:.2f}×", 16)
    line((691, 149), (691, 446), "#879bb2")
    if latest:
        line((567, 149), (567, 446), "#879bb2")
        d.text(409, 110, "Route ranks", 17)
        d.text(578, 110, "Tile dispatch", 17)
        d.text(740, 110, "Grouped prefill", 17)
    else:
        d.text(458, 114, "Route ranks", 17)
        d.text(754, 114, "Prefill", 17)
    for i in range(14):
        label = str(2**i)
        d.text(102 + 62 * i - len(label) * 5, 460, label, 16)
    for skew, color in enumerate([blue, orange]):
        x = 49 + skew * 170
        line((x - 15, 120), (x + 15, 120), color, 3)
        marker(x, 120, color, skew)
        d.text(x + 23, 109, "Skewed" if skew else "Balanced", 17)
        points = []
        for i in range(skew, 14):
            name = f"q{2**i}" + ("s" if skew else "")
            speedup = cases[name]["graph"]["comparisons"][0]["speedup"]
            points.append((102 + 62 * i, ordinate(speedup)))
        for p, q in itertools.pairwise(points):
            line(p, q, color, 3)
        for x, y in points:
            marker(x, y, color, skew)
    d.text(
        32,
        509,
        "Token count doubles at each tick. The two routing patterns coincide at one token.",
        17,
    )
    suffix = "-latest" if latest else ""
    d.save(f"{folder}/speedup{suffix}")


if __name__ == "__main__":
    row_waves()
    contributions()
    reuse_rows()
    sorted_weights()
    tile_dispatch()
    valid_routes()
    repeat_padding()
    grid_stride()
    draw_speedups()
    draw_speedups(latest=True)
