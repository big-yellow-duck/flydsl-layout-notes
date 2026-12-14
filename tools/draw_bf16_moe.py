"""Regenerate BF16 MoE lesson figures with Pillow."""

from draw_lesson_visuals import BLUE, GOLD, GRAY, PURPLE, TEAL, Diagram

ASSETS = "01-gpu-programming/15-bf16-moe"


def routes():
    d = Diagram(350, "A route identifies a token and a top-k slot")
    for x, title in (
        (33, "Token"),
        (165, "Slot 0 (expert, route)"),
        (432, "Slot 1 (expert, route)"),
    ):
        d.text(x, 78, title, 21)
    for token, pair in enumerate(((0, 1), (1, 0), (0, 2))):
        y = 124 + token * 54
        d.cell(33, y, str(token), GRAY, 86)
        for slot, expert in enumerate(pair):
            route = 2 * token + slot
            d.cell(
                165 + slot * 267,
                y,
                f"Expert {expert} / route {route}",
                (GOLD, BLUE, TEAL)[expert],
                250,
            )
    d.card(726, 124, 203, "Route 3", "Token 1, slot 1", GOLD)
    d.text(
        33,
        304,
        "Multiply each down projection by its route weight before summing by token.",
        19,
    )
    d.save(f"{ASSETS}/00-naive/route-order")


def worklist():
    d = Diagram(385, "Group routes so an output tile uses a single expert")
    for x, label in (
        (33, "Expert"),
        (166, "Compact rows"),
        (359, "Route IDs in the rows"),
        (688, "WMMA M tile"),
    ):
        d.text(x, 76, label, 20)
    entries = [
        ("0", "[0, 3)", "{0, 3, 4}", "Tile 0 • 3 valid", GOLD),
        ("1", "[3, 5)", "{1, 2}", "Tile 1 • 2 valid", BLUE),
        ("2", "[5, 6)", "{5}", "Tile 2 • 1 valid", TEAL),
        ("3", "[6, 6)", "{}", "0 tiles", GRAY),
    ]
    for index, (expert, rows, ids, tile, color) in enumerate(entries):
        y = 123 + index * 50
        for x, value, width in (
            (33, expert, 116),
            (166, rows, 178),
            (359, ids, 310),
            (688, tile, 240),
        ):
            d.cell(x, y, value, color, width)
    d.text(
        33,
        338,
        "The sets show membership. Atomic scatter may choose any order within each set.",
        19,
    )
    d.save(f"{ASSETS}/01-grouped-wmma/expert-worklist")


def epilogues():
    d = Diagram(325, "Keep the gate and up accumulators in the projection")
    d.card(33, 77, 263, "Gate/up WMMA", "FP32 gate and up", BLUE)
    d.arrow(305, 120, 337, 120)
    d.card(347, 77, 263, "SwiGLU epilogue", "Round gate and up to BF16", TEAL)
    d.arrow(619, 120, 651, 120)
    d.card(661, 77, 266, "Down WMMA", "FP32 expert result", BLUE)
    d.card(33, 184, 263, "Weighted down", "Weight and round to BF16", GOLD)
    d.arrow(305, 227, 337, 227)
    d.card(347, 184, 263, "Token reduction", "Accumulate in FP32", PURPLE)
    d.arrow(619, 227, 651, 227)
    d.card(661, 184, 266, "Output", "Return BF16", TEAL)
    d.text(
        33,
        290,
        "Read left to right across the top, then continue on the bottom row.",
        17,
    )
    d.save(f"{ASSETS}/02-fused/epilogues")


def course_figures():
    d = Diagram(324, "One token, two selected experts")
    d.card(33, 75, 250, "Router logits", "[2, 1, 0]", BLUE)
    d.arrow(290, 118, 329, 118)
    d.card(338, 75, 280, "Top two after softmax", "IDs 0, 1  /  0.7311, 0.2689", GOLD)
    d.arrow(626, 118, 656, 118)
    d.card(664, 75, 264, "Weighted sum", "[1.2656, 0.1963]", TEAL)
    d.text(33, 192, "Expert 0", 20)
    d.text(33, 246, "Expert 1", 20)
    for y, row, weight, result in [
        (180, "[1.4609, 0]", "0.7311", "[1.0703, 0]"),
        (234, "[0.7305, 0.7305]", "0.2689", "[0.1963, 0.1963]"),
    ]:
        d.cell(155, y, row, BLUE, 225)
        d.cell(398, y, "× " + weight, GOLD, 172)
        d.arrow(583, y + 21, 642, y + 21)
        d.cell(658, y, result, TEAL, 270)
    d.save(f"{ASSETS}/00-naive/router")
    d = Diagram(270, "Decode · four adjacent lanes per output channel")
    for lane in range(8):
        x = 33 + 112 * lane
        color = BLUE if lane < 4 else TEAL
        d.cell(x, 78, f"Lane {lane}", color, 105)
        d.cell(x, 130, f"K {lane % 4}, {lane % 4 + 4}", color, 105)
    d.text(33, 202, "Channel 0  /  lane 0 stores", 19)
    d.text(481, 202, "Channel 1  /  lane 4 stores", 19)
    d.save(f"{ASSETS}/03-decode/lanes")
    d = Diagram(320, "Prefill · four K stages for a dot of length 97")
    for i, label in enumerate(("0–31", "32–63", "64–95", "96 + padding")):
        x = 33 + i * 225
        d.cell(x, 76, label, BLUE, 210)
        d.cell(x, 132, f"Publish stage {i}", TEAL, 210)
        d.cell(x, 188, f"Compute {i}", GOLD, 210)
    d.text(
        33,
        258,
        "Before computing stage 0 from LDS, load stage 1 into registers. Publish it afterward.",
        18,
    )
    d.save(f"{ASSETS}/04-prefill/stages")
    d = Diagram(326, "Scheduling · 70 routes for expert 0 and 4 for expert 1")
    for i, rows in enumerate([16, 16, 16, 16, 6, 4]):
        x = 33 + 149 * i
        color = BLUE if i < 4 else GOLD if i == 4 else TEAL
        d.cell(x, 76, f"Tile {i}", color, 139)
        d.cell(x, 128, f"{rows} rows", color, 139)
    d.text(33, 196, "Expert 0, group of four", 19)
    d.text(629, 196, "Tail", 19)
    d.text(778, 196, "Expert 1", 19)
    d.text(
        33,
        258,
        "With two column tiles, the first eight blocks visit tiles 0–3 twice, once per column tile.",
        18,
    )
    d.save(f"{ASSETS}/05-expert-scheduling/groups")
    d = Diagram(300, "Dispatch · 32 experts and two routes per token")
    for i, (t, h, path) in enumerate(
        [(2, 1024, "GEMV"), (2, 1025, "Direct WMMA"), (3, 1024, "Grouped WMMA")]
    ):
        x = 33 + 300 * i
        d.card(
            x,
            78,
            280,
            f"T = {t}, H = {h}, I = 64",
            f"{t * 2} routes",
            (BLUE, GOLD, TEAL)[i],
        )
        d.cell(x, 189, path, (BLUE, GOLD, TEAL)[i], 280)
    d.save(f"{ASSETS}/06-adaptive-dispatch/paths")


if __name__ == "__main__":
    routes()
    worklist()
    epilogues()
    course_figures()
