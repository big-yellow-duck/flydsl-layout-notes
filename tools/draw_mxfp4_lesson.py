"""Draw the MXFP4 block scales, scalar decode, fused suffix, and register lookup."""

from draw_lesson_visuals import BLUE, GOLD, TEAL, Diagram
from draw_wave_tiles import describe, down_arrow

BASE = "01-gpu-programming/14-quantized-matmul/01-mxfp4-w4a16"


def block_scales():
    d = Diagram(380, "One scale per column in each K block")
    describe(
        d,
        "B has 33 rows and 3 columns. Each group of up to 32 K rows has "
        "one scale per column. In column 1, scale bytes 127 and 126 "
        "decode to multipliers 1 and 0.5.",
    )
    d.text(
        32,
        70,
        "B has shape (33, 3). The cells show E8M0 bytes and their multipliers.",
        21,
    )
    for column in range(3):
        d.text(334 + column * 194, 124, f"Column {column}", 21)
    for block, (label, values) in enumerate(
        (
            ("K rows 0–31", ("128 to 2", "127 to 1", "126 to 0.5")),
            ("K row 32", ("129 to 4", "126 to 0.5", "125 to 0.25")),
        )
    ):
        y = 180 + block * 64
        d.text(32, y + 7, label, 22)
        for column, value in enumerate(values):
            d.cell(310 + column * 194, y, value, GOLD if column == 1 else BLUE, 178)
    d.text(
        32,
        319,
        "In column 1, code 0x1 (0.5) gives 0.5 in block 0 and 0.25 in block 1.",
        21,
    )
    d.save(f"{BASE}/01-mxfp4-format/block-scales")


def unfused_decode():
    d = Diagram(440, "The unfused path materializes dense weights")
    describe(
        d,
        "The FlyDSL decoder reads two rows of 17 packed bytes and two "
        "rows of two scale bytes. It writes a contiguous (2, 33) BF16 "
        "weight matrix. A separate linear operation reads that matrix and "
        "activations of shape (2, 33) to produce a (2, 2) result.",
    )
    d.card(
        32,
        92,
        893,
        "Decode the packed weights on the GPU",
        "Packed W (2, 17) and E8M0 scales (2, 2) total 38 bytes.",
        GOLD,
    )
    down_arrow(d, 478, 182, 207)
    d.card(
        32,
        212,
        893,
        "Write dense BF16 W (2, 33) to global memory",
        "The complete intermediate occupies 132 bytes.",
        TEAL,
    )
    down_arrow(d, 478, 302, 327)
    d.card(
        32,
        332,
        893,
        "Run a separate BF16 linear operation",
        "Read W (2, 33) and activations A (2, 33) to produce C (2, 2).",
        BLUE,
    )
    d.save(f"{BASE}/02-scalar-dequant/scalar-decode")


def draw():
    d = Diagram(634, "14.1 - Decode five packed B values at the physical edge")
    describe(
        d,
        "The last row of B starts the N=72 suffix on the high nibble of byte 1768. Three packed bytes and five block-scale bytes decode into BF16 for the LDS tile.",
    )
    d.text(32, 68, "Follow B[45, 72:77] in the 17 x 77 x 46 example.", 23)
    d.card(32, 122, 331, "Packed bytes 1768–1770", "0xe8, 0x68, 0x52", GOLD)
    d.card(
        378,
        122,
        547,
        "Load 2 bytes, then 1 byte",
        "Shift right by 4 bits to start at nibble 3537.",
        BLUE,
    )
    d.arrow(365, 166, 376, 166)
    d.text(32, 232, "K block 1 supplies five scale bytes at offsets 149–153.", 21)
    d.text(32, 269, "Load four scale bytes and one scale byte.", 18)

    rows = [
        ("N column", (72, 73, 74, 75, 76), BLUE),
        ("E2M1 code", ("0xe", "0x8", "0x6", "0x2", "0x5"), GOLD),
        ("E8M0 byte", (125, 125, 125, 126, 126), GOLD),
        ("Decoded BF16", ("−1.0", "−0.0", "1.0", "0.5", "1.5"), TEAL),
    ]
    for row, (title, items, color) in enumerate(rows):
        y = 312 + row * 52
        d.text(32, y + 8, title, 20)
        for col, value in enumerate(items):
            d.cell(256 + col * 132, y, value, color, 124)

    d.text(
        32,
        547,
        "Write the decoded vector into B's LDS tile. The C store stops at N = 77.",
        20,
    )
    d.text(
        32,
        583,
        "C[16, 76] accumulates across all 46 K values and rounds to 2.28125.",
        18,
    )
    d.save(f"{BASE}/mxfp4-w4a16")


def register_lookup():
    d = Diagram(464, "Two register lookups decode the magnitudes of eight weights")
    describe(
        d,
        "Packed bytes 0x91, 0xb2, 0xd4, and 0xf6 supply even selectors "
        "1, 2, 4, 6 and odd selectors 1, 3, 5, 7. The register table returns "
        "doubled magnitudes 1, 2, 4, 8 and 1, 3, 6, 12 respectively.",
    )
    d.text(
        32,
        68,
        "Register table [0, 1, 2, 3 | 4, 6, 8, 12] stores twice each magnitude.",
        21,
    )
    rows = (
        ("Packed bytes", ("0x91", "0xb2", "0xd4", "0xf6"), BLUE),
        ("Even selectors", (1, 2, 4, 6), GOLD),
        ("Even table bytes", (1, 2, 4, 8), TEAL),
        ("Odd selectors", (1, 3, 5, 7), GOLD),
        ("Odd table bytes", (1, 3, 6, 12), TEAL),
    )
    for row, (label, values, color) in enumerate(rows):
        y = 121 + row * 56
        d.text(32, y + 9, label, 21)
        for column, value in enumerate(values):
            d.cell(286 + column * 156, y, value, color, 146)
    d.text(
        32,
        415,
        "Interleave even and odd results, then apply each original sign and scale.",
        21,
    )
    d.save(f"{BASE}/04-lut-decode/register-lookup")


def lut_word_ownership():
    d = Diagram(416, "A 32-lane block decodes one channel")
    describe(
        d,
        "Each scale covers four lanes and 32 weights. Across eight scale slots, "
        "one block reads 128 bytes and writes 256 BF16 weights. Lane 4 begins "
        "at packed byte 16 and uses the second scale.",
    )
    d.text(
        32, 74, "Each lane owns four packed bytes and eight adjacent BF16 outputs.", 22
    )
    rows = (
        ("Scale slot", [str(group) for group in range(8)], GOLD),
        ("Lanes", [f"{4 * group}–{4 * group + 3}" for group in range(8)], BLUE),
        (
            "K in the tile",
            [f"{32 * group}–{32 * group + 31}" for group in range(8)],
            TEAL,
        ),
    )
    for row, (label, values, color) in enumerate(rows):
        y = 132 + row * 55
        d.text(32, y + 9, label, 20)
        for group, value in enumerate(values):
            d.cell(176 + group * 94, y, value, color, 89)
    d.text(32, 323, "Lane 4 starts at packed byte 16 and writes K slots 32–39.", 21)
    d.text(
        32,
        364,
        "Its scale slot is 1. All offsets are relative to the selected tile.",
        21,
    )
    d.save(f"{BASE}/01-mxfp4-format/03-register-lut/word-ownership")


if __name__ == "__main__":
    block_scales()
    unfused_decode()
    draw()
    register_lookup()
    lut_word_ownership()
