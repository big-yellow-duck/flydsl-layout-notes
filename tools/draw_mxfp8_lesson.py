"""Draw the format, decoder, and matmul examples in the MXFP8 series."""

from draw_lesson_visuals import BLUE, GOLD, TEAL, Diagram
from draw_wave_tiles import describe

BASE = "01-gpu-programming/14-quantized-matmul/mxfp8/rdna3/w8a16"
FORMAT = "01-gpu-programming/14-quantized-matmul/mxfp8/format"


def draw_format():
    d = Diagram(382, "Two scale bytes for 46 E4M3FN values")
    describe(d, "K 31 uses scale 127. K 32 and 44 use scale 119.")
    d.card(32, 70, 424, "K = 0 through 31", "Scale byte 127 gives a factor of 1", GOLD)
    d.card(
        488, 70, 440, "K = 32 through 45", "Scale byte 119 gives a factor of 2⁻⁸", GOLD
    )
    for x, index, raw, value in (
        (32, 31, "0x01 = 2⁻⁹", "2⁻⁹ × 1 = 2⁻⁹"),
        (338, 32, "0x81 = −2⁻⁹", "−2⁻⁹ × 2⁻⁸ = −2⁻¹⁷"),
        (644, 44, "0x7e = 448", "448 × 2⁻⁸ = 1.75"),
    ):
        d.card(x, 189, 284, f"K = {index}", raw, BLUE)
        d.text(x + 12, 305, value, 19)
    d.text(32, 351, "The scale group of coordinate k is k // 32.", 19)
    d.save(f"{FORMAT}/01-dequant-1d/scale-boundary")


def draw_vector():
    d = Diagram(460, "A and B share scales along K")
    describe(
        d,
        "For A one lane reads eight neighboring K values. For long B one lane reads four neighboring columns over eight K rows.",
    )
    d.card(
        32,
        70,
        420,
        "A · Eight K positions from one row",
        "Example chunk A[16, 32:40]",
        BLUE,
    )
    d.arrow(476, 113, 537, 113)
    d.card(
        557, 70, 371, "One scale byte", "A scale[16, 1] feeds all eight values", GOLD
    )
    d.card(
        32, 187, 420, "B · Four contiguous columns", "Example span B[40, 72:76]", BLUE
    )
    d.arrow(476, 230, 537, 230)
    d.card(557, 187, 371, "Four scale bytes", "B scale[1, 72:76], one per column", GOLD)
    d.card(
        32,
        305,
        420,
        "Next seven B rows on the same lane",
        "Rows 41–47 have K // 32 = 1",
        TEAL,
    )
    d.arrow(476, 348, 537, 348)
    d.card(
        557,
        305,
        371,
        "Reuse those four scale bytes",
        "Only the E4M3FN input rows change",
        TEAL,
    )
    d.text(
        32,
        425,
        "Complete spans use vector copies. A short span uses smaller copy atoms.",
        19,
    )
    d.save(f"{FORMAT}/02-vector-dequant/scale-ownership")


def draw_unfused():
    d = Diagram(412, "Two BF16 decoder outputs feed one matmul")
    describe(
        d,
        "Decode A and B in two launches, then multiply their full BF16 outputs in a third launch.",
    )
    d.card(32, 76, 254, "A bytes and scales", "(17, 46) and (17, 2)", BLUE)
    d.card(32, 196, 254, "B bytes and scales", "(46, 77) and (2, 77)", BLUE)
    d.arrow(305, 119, 364, 119)
    d.arrow(305, 239, 364, 239)
    d.card(385, 76, 249, "Decoded BF16 A", "Global · 17 × 46 × 2 bytes", GOLD)
    d.card(385, 196, 249, "Decoded BF16 B", "Global · 46 × 77 × 2 bytes", GOLD)
    d.arrow(652, 119, 717, 159)
    d.arrow(652, 239, 717, 199)
    d.card(734, 136, 194, "BF16 matmul", "C[16, 76] = 2.40625", TEAL)
    d.text(32, 333, "Both BF16 matrices are written by decode and read by matmul.", 20)
    d.text(
        32,
        373,
        "The timed graph starts at the original FP8 bytes and ends at BF16 C.",
        19,
    )
    d.save(f"{BASE}/02-dequant-matmul/decode-then-matmul")


def draw_fused():
    d = Diagram(558, "14.2 - Two scale lookups for one MXFP8 product")
    describe(
        d,
        "K coordinate 44 lies in the second MX block of A and B. A row 16 uses scale 119 and B column 76 uses scale 120. The decoded BF16 pair contributes 0.765625 to C[16,76].",
    )
    d.text(32, 69, "Follow K = 44 in the dot product for C[16, 76].", 23)
    d.text(32, 109, "Both operands select K block 44 // 32 = 1.", 20)

    for y, value_title, raw, scale_title, scale, decoded in (
        (
            158,
            "A[16, 44]",
            "Byte 780 = 0x7e",
            "A scale[16, 1]",
            "Byte 33 = 119",
            "448 × 2⁻⁸ = 1.75",
        ),
        (
            279,
            "B[44, 76]",
            "Byte 3464 = 0x66",
            "B scale[1, 76]",
            "Byte 153 = 120",
            "56 × 2⁻⁷ = 0.4375",
        ),
    ):
        d.card(32, y, 232, value_title, raw, BLUE)
        d.text(280, y + 27, "+", 22)
        d.card(315, y, 252, scale_title, scale, GOLD)
        d.arrow(581, y + 44, 622, y + 44)
        d.card(639, y, 286, "BF16 staging value", decoded, TEAL)

    d.text(32, 423, "This K coordinate contributes 1.75 × 0.4375 = 0.765625.", 21)
    d.text(
        32, 462, "WMMA accumulates the 46 terms in FP32. BF16 C[16, 76] is 2.40625.", 20
    )
    d.text(
        32,
        506,
        "A's scale is shared along a row. B's scale is shared down a column.",
        18,
    )
    d.save(f"{BASE}/03-fused-dequant-matmul/blockscale-lookups")


if __name__ == "__main__":
    draw_format()
    draw_vector()
    draw_unfused()
    draw_fused()
