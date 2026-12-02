"""Reproduce the NVFP4 lesson figures."""

from draw_lesson_visuals import BLUE, GOLD, TEAL, Diagram
from draw_wave_tiles import describe

BASE = "01-gpu-programming/14-quantized-matmul/03-nvfp4-w4a16"
FORMAT = f"{BASE}/01-nvfp4-format"


def vector_groups():
    d = Diagram(308, "One E4M3FN scale covers 16 consecutive weights")
    describe(
        d, "The vector has 17 weights. The last packed byte uses only its low nibble."
    )
    d.card(32, 78, 435, "Weights 0–15", "Bytes 0–7, scale byte 0x38 = 1.", BLUE)
    d.card(493, 78, 435, "Weight 16", "Low nibble of byte 8, scale 0x3c = 1.5.", GOLD)
    d.card(
        32, 192, 435, "Byte 0 is 0x32", "Low 0x2 gives 0.5, high 0x3 gives 0.75.", TEAL
    )
    d.card(
        493,
        192,
        435,
        "Byte 8 is 0xf2",
        "Low 0x2 gives 0.75. High 0xf is padding.",
        TEAL,
    )
    d.save(f"{FORMAT}/01-dequant-1d/group-boundary")


def checkpoint_rows():
    d = Diagram(360, "Each checkpoint channel has its own packed K axis")
    describe(
        d,
        "Two channels have nine packed bytes and two scale bytes each. The two channels use different tail scales.",
    )
    for i, (row, value, scale, result) in enumerate(
        ((0, "0x32", "0x3c", "0.75"), (1, "0x54", "0x01", "0.001953125"))
    ):
        y = 91 + 106 * i
        d.text(32, y + 8, f"Channel {row}", 20)
        d.cell(190, y, f"Bytes 0–7: {value}", BLUE, 234)
        d.cell(425, y, f"Byte 8 low: 0x{value[-1]}", GOLD, 211)
        d.cell(637, y, f"Tail scale: {scale}", GOLD, 290)
        d.text(
            190,
            y + 56,
            f"Lane 8 at one byte per lane writes W[{row}, 16] = {result}.",
            19,
        )
    d.text(32, 313, "K = 17. Each row has nine packed bytes and two scale bytes.", 20)
    d.save(f"{FORMAT}/02-dequant-2d/checkpoint-rows")


def word_selectors():
    d = Diagram(322, "Two register lookups decode one packed word")
    describe(
        d,
        "The word 0x32323232 gives four even selectors of two and four odd selectors of three.",
    )
    d.text(
        32, 72, "Channel 0, lane 0 owns K slots 0–7. Its packed word is 0x32323232.", 20
    )
    for y, label, value, color in (
        (122, "Packed bytes", "0x32", BLUE),
        (174, "Even selectors", "0x2", GOLD),
        (226, "Odd selectors", "0x3", TEAL),
    ):
        d.text(32, y + 9, label, 20)
        for slot in range(4):
            d.cell(272 + 165 * slot, y, value, color, 155)
    d.text(
        32,
        285,
        "Scale 0x38 and tensor multiplier 0.5 give four pairs of (0.5, 0.75).",
        18,
    )
    d.save(f"{FORMAT}/03-register-lut/word-selectors")


def e4m3_paths():
    d = Diagram(306, "Normal and subnormal E4M3FN scales take different paths")
    describe(
        d,
        "0x3c has exponent 7 and mantissa 4. 0x01 has exponent zero and mantissa one.",
    )
    d.card(32, 77, 427, "Normal scale 0x3c", "Exponent 7, mantissa 4.", BLUE)
    d.card(491, 77, 437, "Subnormal scale 0x01", "Exponent 0, mantissa 1.", GOLD)
    d.card(32, 182, 427, "FP32 bits 0x3fc00000", "The scale is 1.5.", TEAL)
    d.card(491, 182, 437, "1 × 2⁻⁹", "The scale is 0.001953125.", TEAL)
    d.save(f"{FORMAT}/04-e4m3-scale/scale-bits")


def group_ownership():
    d = Diagram(320, "One lane can reuse a scale across two packed words")
    describe(
        d,
        "In both layouts the two words use scale slot zero. The scale is read by two lanes in the first layout and by one in the second.",
    )
    for y, lhs, rhs, color in (
        (81, "Lane 0 · K 0–7", "Lane 1 · K 8–15", BLUE),
        (173, "Lane 0 · K 0–7", "Lane 0 · K 8–15", TEAL),
    ):
        d.cell(32, y, lhs, color, 236)
        d.cell(269, y, rhs, color, 238)
        d.arrow(527, y + 21, 571, y + 21)
        d.cell(591, y, "Scale slot 0 (0x38)", GOLD, 325)
    d.text(
        32,
        268,
        "The lower layout loads eight packed bytes and writes 16 BF16 values per lane.",
        19,
    )
    d.save(f"{FORMAT}/05-scale-reuse/group-ownership")


def decoder_traffic():
    d = Diagram(255, "A full 16-weight group moves 41 logical bytes")
    describe(
        d,
        "One group reads eight FP4 bytes and one scale byte, then writes 32 BF16 bytes. The tensor-scale word is shared.",
    )
    d.card(32, 92, 251, "Read 8 bytes", "16 E2M1 codes.", BLUE)
    d.card(304, 92, 265, "Read 1 byte", "One E4M3FN scale.", GOLD)
    d.card(593, 92, 335, "Write 32 bytes", "16 BF16 values.", TEAL)
    d.text(32, 208, "Count the shared FP32 tensor scale once per matrix.", 19)
    d.save(f"{FORMAT}/06-tune-dequant/decoder-traffic")


def scale_boundary():
    d = Diagram(330, "A K-block boundary changes the block scale")
    describe(d, "Two equal FP4 codes in column 1 decode to 0.5 and 0.75.")
    d.text(32, 73, "Column 1 of B has tensor scale 0.5 in both blocks.", 22)
    d.card(
        32, 127, 433, "B[15, 1] uses scale row 0", "Code 0x2 = 1. Scale 0x38 = 1.", BLUE
    )
    d.card(
        493,
        127,
        433,
        "B[16, 1] uses scale row 1",
        "Code 0x2 = 1. Scale 0x3c = 1.5.",
        GOLD,
    )
    d.text(46, 250, "BF16 result   1 × 1 × 0.5 = 0.5", 22)
    d.text(507, 250, "BF16 result   1 × 1.5 × 0.5 = 0.75", 22)
    d.save(f"{BASE}/01-nvfp4-format/scale-boundary")


def one_weight():
    d = Diagram(390, "One GPU thread decodes B[16, 1]")
    describe(d, "Thread 17 of block 2 reads a packed nibble and two scale values.")
    d.text(32, 72, "Block 2, thread 17 owns flat index 145.", 22)
    d.card(32, 125, 276, "Packed byte 72", "0x29 gives high nibble 0x2", GOLD)
    d.card(341, 125, 270, "Block scale [1, 1]", "E4M3 byte 0x3c gives 1.5", GOLD)
    d.card(644, 125, 281, "Tensor scale [0]", "FP32 value 0.5", BLUE)
    d.card(
        32,
        261,
        893,
        "Store B[16, 1] = 1 × 1.5 × 0.5 = 0.75",
        "Round to BF16 for stage 15.",
        TEAL,
    )
    d.save(f"{BASE}/02-scalar-dequant/one-weight")


def scale_ownership():
    d = Diagram(410, "A 32-row stage spans two NVFP4 blocks")
    describe(d, "Lane 0 owns columns 0 through 7 and four K slots per block.")
    d.text(32, 71, "Lane 0 owns B columns 0 through 7.", 22)
    for i, (label, ks, color) in enumerate(
        (
            ("Scale word from row 0", (0, 4, 8, 12), BLUE),
            ("Scale word from row 1", (16, 20, 24, 28), GOLD),
        )
    ):
        y = 126 + i * 100
        d.text(32, y + 8, label, 20)
        for j, k in enumerate(ks):
            d.cell(305 + j * 143, y, k, color if k < 17 else "#e2e8f0", 134)
        d.text(
            306,
            y + 52,
            "All four K slots are valid."
            if i == 0
            else "K = 17. Slots 20, 24, and 28 publish zeros.",
            18,
        )
    d.text(
        32,
        346,
        "The cells show K coordinates, and each scale word holds eight column scales.",
        19,
    )
    d.save(f"{BASE}/03-fused-staging/scale-ownership")


def register_lookup():
    d = Diagram(420, "Two register lookups expand eight E2M1 magnitudes")
    describe(
        d, "Four packed bytes give two sets of selectors and FP32 magnitude bytes."
    )
    d.text(32, 66, "Packed B values for row 16, columns 0 through 7.", 21)
    rows = (
        ("Packed bytes", ("0x29", "0x43", "0x65", "0xf7"), BLUE),
        ("Even selectors", (1, 3, 5, 7), GOLD),
        ("Even table bytes", ("0xfc", "0xff", "0x01", "0x03"), TEAL),
        ("Odd selectors", (2, 4, 6, 7), GOLD),
        ("Odd table bytes", ("0xfe", "0x00", "0x02", "0x03"), TEAL),
    )
    for i, (label, values, color) in enumerate(rows):
        y = 108 + i * 52
        d.text(32, y + 8, label, 20)
        for j, val in enumerate(values):
            d.cell(290 + j * 150, y, val, color, 140)
    d.text(
        32,
        378,
        "Rebuild signed FP32 weights, then apply the block scale and tensor scale.",
        19,
    )
    d.save(f"{BASE}/04-lut-decode/lookup")


def decoded_scale_reuse():
    d = Diagram(419, "Decode one scale word and publish its owned K slots")
    describe(
        d,
        "Lane 0 decodes eight FP32 scales for each scale slot. Slot 0 supplies K rows 0, 4, 8, 12. Slot 1 supplies row 16 and three padded slots.",
    )
    d.text(32, 69, "Lane 0, B columns 0 through 7. Cells show K coordinates.", 21)
    for i, (color, coordinates) in enumerate(
        ((BLUE, (0, 4, 8, 12)), (GOLD, (16, 20, 24, 28)))
    ):
        y = 123 + i * 111
        d.card(
            32,
            y,
            350,
            f"Decode scale slot {i}",
            "Keep eight FP32 scales in registers.",
            color,
        )
        d.arrow(388, y + 42, 427, y + 42)
        for j, k in enumerate(coordinates):
            d.cell(447 + j * 117, y + 23, k, color if k < 17 else "#e2e8f0", 106)
    d.text(32, 359, "For K = 17, rows 20, 24, and 28 publish zeros.", 20)
    d.save(f"{BASE}/05-scale-reuse/decoded-scale-reuse")


if __name__ == "__main__":
    vector_groups()
    checkpoint_rows()
    word_selectors()
    e4m3_paths()
    group_ownership()
    decoder_traffic()
    scale_boundary()
    one_weight()
    scale_ownership()
    register_lookup()
    decoded_scale_reuse()
