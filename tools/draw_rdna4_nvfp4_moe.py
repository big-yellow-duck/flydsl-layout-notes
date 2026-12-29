"""Draw the worked examples in the RDNA 4 NVFP4 W8A8 lessons (Pillow)."""

from draw_lesson_visuals import BLUE, GOLD, GRAY, PURPLE, TEAL, Diagram
from draw_nvfp4_moe import row, three

ROOT = "01-gpu-programming/17-quantized-moe/nvfp4/rdna4"
W8A8 = f"{ROOT}/w8a8"


def expert():
    d = Diagram(408, "One packed byte represents two columns in the same K16 group")
    d.text(
        32,
        70,
        "Expert 1   ·   channel 2   ·   byte 8 = 0xB2   ·   block 1 spans K = 16 to 31",
    )
    row(
        d,
        108,
        ["High nibble   B   =   1011", "Low nibble   2   =   0010"],
        [GOLD, BLUE],
        20,
    )
    d.text(32, 175, "Expand the low nibble first. Keep the two scale tensors separate.")
    row(d, 215, ["K = 16      FP8 +1", "K = 17      FP8 −1.5"], [BLUE, GOLD], 20)
    row(
        d,
        267,
        ["+1 × 1.5 × 0.5   =   +0.75", "−1.5 × 1.5 × 0.5   =   −1.125"],
        [BLUE, GOLD],
        20,
    )
    d.text(32, 342, "The projection applies the block scale 1.5 and expert factor 0.5.")
    d.save(f"{ROOT}/format/04-fp8-experts/expand")


def routes():
    d = Diagram(444, "Route 4 goes to padded row 17 and returns to token 2, slot 0")
    row(d, 74, ["Token 0", "Token 1", "Token 2"], [GRAY] * 3)
    row(
        d,
        127,
        [
            "r0  to  e1",
            "r1  to  e0",
            "r2  to  e0",
            "r3  invalid",
            "r4  to  e1",
            "r5  to  e3",
        ],
        [GOLD, BLUE, BLUE, GRAY, GOLD, PURPLE],
    )
    for i, (name, detail, color) in enumerate(
        [
            ("Expert 0", "r1, r2   to   rows 0, 1", BLUE),
            ("Expert 1", "r0, r4   to   rows 16, 17", GOLD),
            ("Expert 3", "r5   to   row 32", PURPLE),
        ]
    ):
        d.card(32 + 308 * i, 206, 276, name, detail, color)
    d.text(
        32,
        315,
        "Scatter by the original route number. Skip the padding and leave r3 zero.",
    )
    row(
        d,
        355,
        ["row 16", "row 0", "row 1", "zero", "row 17", "row 32"],
        [GOLD, BLUE, BLUE, GRAY, GOLD, PURPLE],
    )
    d.save(f"{W8A8}/01-routed-matmul/restore")


def gate():
    d = Diagram(397, "One token row feeds both halves of expert 1")
    d.text(
        32,
        70,
        "Route 3   ·   two slots per token   ·   3 = 1 × 2 + 1   ·   token 1, slot 1",
    )
    d.card(32, 169, 234, "Token 1", "One FP8 K16 slice", BLUE)
    for j, (name, index, color) in enumerate(
        [("Gate", "n", GOLD), ("Up", "I + n", PURPLE)]
    ):
        y = 115 + 110 * j
        d.arrow(270, 212, 326, y + 43)
        d.card(332, y, 258, f"{name} row {index}", "Dot × own block scale", color)
        d.arrow(596, y + 43, 651, 212)
    d.card(658, 169, 270, "Activated product", "Write mid[1, 1, n]", TEAL)
    d.text(
        32,
        340,
        "Finish all K steps and restore both projection scales before the activation.",
    )
    d.save(f"{W8A8}/02-gate-up/paired")


def down():
    d = Diagram(421, "The same intermediate value can use two different FP8 codes")
    d.text(32, 68, "One token, two routes. Each row has its own peak after gate/up.")
    for j, (peak, divisor, code, value, coef, product, color) in enumerate(
        [
            (7, 64, 224, "4", "0.75", "3", BLUE),
            (14, 32, 112, "−2", "0.25", "−0.5", GOLD),
        ]
    ):
        y = 112 + j * 105
        three(
            d,
            y,
            [
                (f"Slot {j}  ·  peak {peak}", f"Row scale = 1/{divisor}", color),
                (f"FP8 value {code}", f"3.5 × {divisor} = {code}", color),
                (f"Down result {value}", f"{value} × {coef} = {product}", color),
            ],
        )
    d.box(32, 335, 896, 55, TEAL)
    d.text(
        48,
        349,
        "Add the BF16 contributions in FP32. Store 3 + (−0.5) = 2.5 in BF16.",
        20,
    )
    d.save(f"{W8A8}/03-down-reduction/rescale")


def permute():
    d = Diagram(438, "The same permutation keeps each activation with its weight")
    d.text(
        32,
        68,
        "The four bytes in a checkpoint word hold even and odd K indices in pairs.",
    )
    row(d, 105, [f"Byte {i}    ({2 * i}, {2 * i + 1})" for i in range(4)], [GRAY] * 4)
    row(d, 180, ["Low nibbles", "High nibbles"], [BLUE, GOLD])
    order = [*range(0, 8, 2), *range(1, 8, 2)]
    for i, name in enumerate(["w", "x"]):
        row(
            d,
            232 + 52 * i,
            [f"{name}[{k}]" for k in order],
            [BLUE] * 4 + [GOLD] * 4,
            20,
        )
    d.text(
        32,
        360,
        "Multiply within each column. Repeat for the second K8 in this K16 group.",
    )
    d.text(32, 391, "Accumulate all 16 products before applying the block scale.")
    d.save(f"{W8A8}/04-packed-wmma/permute")


def direct():
    d = Diagram(428, "Lane 7 visits four K16 groups when H = 2,048")
    d.text(32, 68, "At each step 32 lanes visit 32 groups. Lane 7 is highlighted.")
    for i in range(4):
        y = 120 + 54 * i
        d.text(32, y + 5, f"Step {i}")
        for lane in range(32):
            d.box(132 + lane * 19, y, 17, 39, GOLD if lane == 7 else BLUE)
        group = 32 * i + 7
        d.text(755, y + 5, f"Group {group}")
    d.text(
        32,
        347,
        "Each lane computes four FP8 dot4 operations per group, then applies the scale.",
    )
    d.text(32, 380, "Shuffle and add across lanes. Lane 0 finishes the channel.")
    d.save(f"{W8A8}/05-direct-decode/groups")


def worklist():
    d = Diagram(420, "Five live routes need four two-row tiles")
    d.text(
        32, 69, "The original slots select experts 2, 0, 2, 1 and 2. Slot 3 is invalid."
    )
    row(
        d,
        108,
        [
            "r0  to  e2",
            "r1  to  e0",
            "r2  to  e2",
            "r3  invalid",
            "r4  to  e1",
            "r5  to  e2",
        ],
        [GOLD, BLUE, GOLD, GRAY, PURPLE, GOLD],
    )
    d.text(
        32,
        177,
        "One possible compact order, with the sorted position before each route",
    )
    row(
        d,
        215,
        ["0    r1", "1    r4", "2    r0", "3    r2", "4    r5"],
        [BLUE, PURPLE, GOLD, GOLD, GOLD],
    )
    d.text(
        32,
        284,
        "Each descriptor gives (expert, start, live rows). Expert 2 spans two tiles.",
    )
    row(
        d,
        323,
        ["(0, 0, 1)", "(1, 1, 1)", "(2, 2, 2)", "(2, 4, 1)"],
        [BLUE, PURPLE, GOLD, GOLD],
        20,
    )
    d.save(f"{W8A8}/06-batched-decode/worklist")


def panel():
    d = Diagram(470, "Eight waves share a 128 × 64 gate/up tile")
    d.text(
        32,
        70,
        "Each wave computes 64 rows × 16 paired channels. One K slice spans 64 values.",
    )
    d.text(256, 116, "Weight panels   ·   reuse down each column")
    for i in range(4):
        d.box(256 + 168 * i, 151, 164, 44, GOLD)
        d.text(265 + 168 * i, 160, f"n = {16 * i} to {16 * i + 15}", 17)
    for j in range(2):
        y = 200 + j * 81
        d.box(32, y, 218, 76, BLUE)
        d.text(42, y + 10, f"Rows {64 * j} to {64 * j + 63}")
        d.text(42, y + 39, "FP8 token panel", 17)
        for i in range(4):
            x = 256 + i * 168
            d.box(x, y, 164, 76, TEAL)
            d.text(x + 18, y + 23, f"Wave {4 * j + i}", 20)
    d.text(
        32, 385, "Each token panel serves four waves. Each gate/up panel serves two."
    )
    d.text(32, 418, "LDS holds 8,192 activation bytes and 8,192 expanded weight bytes.")
    d.save(f"{W8A8}/07-prefill/reuse")


def selector():
    d = Diagram(389, "The selector switches presets between 22 and 23 tokens")
    d.text(32, 68, "For a known geometry, find the two neighboring powers of two.")
    row(
        d,
        110,
        [
            "16",
            "17",
            "18",
            "19",
            "20",
            "21",
            "22",
            "23",
            "24",
            "25",
            "26",
            "…",
            "31",
            "32",
        ],
        [BLUE] * 7 + [GOLD] * 7,
        20,
    )
    row(d, 162, ["Use the 16-token preset", "Use the 32-token preset"], [BLUE, GOLD])
    d.text(
        32, 239, "Compare M² with 16 × 32 = 512. The switch is halfway in log space."
    )
    d.card(32, 282, 428, "22 × 22 = 484", "484 < 512   gives    16", BLUE)
    d.card(500, 282, 428, "23 × 23 = 529", "529 > 512   gives    32", GOLD)
    d.save(f"{W8A8}/08-selector/neighbors")


if __name__ == "__main__":
    expert()
    routes()
    gate()
    down()
    permute()
    direct()
    worklist()
    panel()
    selector()
