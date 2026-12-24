"""Draw the lane traces for NVFP4 expert decoding."""

from draw_lesson_visuals import BLUE, GOLD, PURPLE, TEAL, Diagram

TRACK = "01-gpu-programming/17-quantized-moe/nvfp4"


def flow(d, y, labels):
    for i, (title, detail, color) in enumerate(labels):
        x = 32 + i * 308
        d.card(x, y, 276, title, detail, color)
        if i < 2:
            d.arrow(x + 277, y + 44, x + 304, y + 44)


def main():
    d = Diagram(390, "01   Follow one selected expert to a single weight")
    d.text(
        32,
        68,
        "Block (0, 0)   ·   lane 51   ·   K = 32   ·   packed row stride = 16 bytes",
    )
    flow(
        d,
        105,
        [
            ("Route 0", "routes[0] = 2", GOLD),
            ("Expert 2, row 1", "64 + 16 + 9 = byte 89", BLUE),
            ("K19, high nibble", "0xD2 gives code 13 (−3)", PURPLE),
        ],
    )
    flow(
        d,
        218,
        [
            ("Scale group 1", "0x40 encodes 2.0", BLUE),
            ("Expert factor", "2.0 × 0.5 = 1.0", GOLD),
            ("out[0, 1, 19]", "−3 × 1.0 = −3", TEAL),
        ],
    )
    d.text(
        32,
        336,
        "Output element 51 belongs to route 0. Expert 2 also supplies the weights for route 2.",
    )
    d.save(TRACK + "/format/01-expert-weights/route")
    d = Diagram(366, "02   One lane owns both nibbles")
    d.text(
        32,
        68,
        "Lane 25   ·   row 1   ·   packed byte 9   ·   scale group 1   ·   combined scale = 1.0",
    )
    flow(
        d,
        106,
        [
            ("Byte 0xD2", "shift right by 0", BLUE),
            ("Low nibble 0x2", "magnitude 1, positive", GOLD),
            ("K18", "out[0, 1, 18] = 1", TEAL),
        ],
    )
    flow(
        d,
        211,
        [
            ("Same byte", "shift right by 4", BLUE),
            ("High nibble 0xD", "magnitude 3, negative", PURPLE),
            ("K19", "out[0, 1, 19] = −3", TEAL),
        ],
    )
    d.text(
        32,
        321,
        "Store two consecutive BF16 values together. The low nibble comes first.",
    )
    d.save(TRACK + "/format/02-nibble-pairs/pair")
    d = Diagram(411, "03   A two-byte load supplies four BF16 values")
    d.text(
        32,
        68,
        "Lane 12   ·   expert 2   ·   row 1   ·   first = 16   ·   combined scale = 1.0",
    )
    for y, items in [
        (108, [("Byte 8   ·   0x91", BLUE), ("Byte 9   ·   0xD2", PURPLE)]),
        (
            163,
            [
                ("K16    0x1", BLUE),
                ("K17    0x9", BLUE),
                ("K18    0x2", PURPLE),
                ("K19    0xD", PURPLE),
            ],
        ),
        (
            218,
            [
                (
                    "Group 1    ·    scale byte 0x40    ·    2.0 × 0.5 = 1.0 for K16 through K31",
                    GOLD,
                )
            ],
        ),
        (273, [("+0.5", TEAL), ("−0.5", TEAL), ("+1", TEAL), ("−3", TEAL)]),
    ]:
        for i, (label, color) in enumerate(items):
            d.cell(32 + i * (896 // len(items)), y, label, color, 896 // len(items))
    d.text(32, 349, "One 64-bit store writes output elements 48–51 in route 0.", 19)
    d.save(TRACK + "/format/03-wide-loads/span")

    d = Diagram(388, "04   A wave reduces one row for one route")
    d.text(
        32,
        68,
        "Block (0, 0)   ·   wave 1   ·   thread 33   ·   lane 1   ·   row 1   ·   K16 through K31",
    )
    flow(
        d,
        108,
        [
            ("Packed byte 9", "0xD2 gives 1 and −3", BLUE),
            ("Activation pair", "x[0, 18:20] = [1, 1]", GOLD),
            ("Lane 1", "1 × 1 + 1 × (−3) = −2", TEAL),
        ],
    )
    flow(
        d,
        218,
        [
            ("Lane 0", "K0 through K15 give 0", BLUE),
            ("Wave reduction", "Other 30 lanes add 0", PURPLE),
            ("Lane 0 stores", "out[0, 1] = −2", TEAL),
        ],
    )
    d.text(
        32,
        336,
        "Sixteen decoded values stay in registers. The output has one FP32 value per route and row.",
    )
    d.save(TRACK + "/rdna3/format/04-inline-dot/wave")

    d = Diagram(380, "05   Reconstruct the FP32 weight from selected bits")
    d.text(
        32,
        68,
        "Thread 33   ·   first K8 word of group 1   ·   slot 3   ·   high nibble of 0xD2",
    )
    flow(
        d,
        107,
        [
            ("Code 13", "Sign 1, magnitude 5", GOLD),
            ("Selector 5", "Lookup byte 0x01", BLUE),
            ("Bits 29 through 22", "0x01 << 22", PURPLE),
        ],
    )
    flow(
        d,
        215,
        [
            ("Code bits 3 and 2", "(13 & 12) << 28", GOLD),
            ("Combine with OR", "FP32 bits 0xC0400000", PURPLE),
            ("Scale and round", "BF16 weight −3", TEAL),
        ],
    )
    d.text(
        32,
        334,
        "The table supplies one byte. The code supplies the two most significant bits.",
    )
    d.save(TRACK + "/rdna3/format/05-register-lookup/bits")

    d = Diagram(380, "06   A palette stores eight scaled magnitudes")
    d.text(
        32,
        68,
        "Route 0   ·   expert 2   ·   scale key 64   ·   factor 0.5   ·   combined scale 1.0",
    )
    for i, v in enumerate(("0", "0.5", "1", "1.5", "2", "3", "4", "6")):
        d.cell(32 + i * 112, 108, f"{i}   /   {v}", GOLD if i == 5 else BLUE, 112)
    d.text(
        32,
        170,
        "Each cell shows the selector and the BF16 magnitude. Selector 5 gives 3.0.",
    )
    flow(
        d,
        215,
        [
            ("BF16 0x4040", "Low 0x40, high 0x40", GOLD),
            ("Code 13 is negative", "High 0x40 XOR 0x80", PURPLE),
            ("Rejoin the bytes", "0xC040 gives −3", TEAL),
        ],
    )
    d.text(
        32,
        334,
        "Key 64 selects the scale row. Selector 5 chooses a magnitude within that row.",
    )
    d.save(TRACK + "/rdna3/format/06-route-palettes/palette")


if __name__ == "__main__":
    main()
