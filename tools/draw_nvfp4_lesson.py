"""Reproduce the NVFP4 lesson and experiment figures."""

from pathlib import Path

from draw_lesson_visuals import BLUE, GOLD, TEAL, Diagram
from draw_wave_tiles import describe

BASE = "01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/w4a16"
FORMAT = "01-gpu-programming/14-quantized-matmul/nvfp4/format"
RDNA3 = "01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/format"


def vector_groups():
    d = Diagram(308, "One E4M3FN scale covers 16 consecutive weights")
    describe(d, "The vector has two complete 16-weight blocks and two scale bytes.")
    d.card(32, 78, 435, "Weights 0–15", "Bytes 0–7, scale byte 0x38 = 1.", BLUE)
    d.card(493, 78, 435, "Weights 16–31", "Bytes 8–15, scale byte 0x3c = 1.5.", GOLD)
    d.card(
        32, 192, 435, "Byte 0 is 0x32", "Low 0x2 gives 0.5, high 0x3 gives 0.75.", TEAL
    )
    d.card(
        493,
        192,
        435,
        "Byte 8 is 0xf2",
        "Low 0x2 gives 0.75, high 0xf gives −4.5.",
        TEAL,
    )
    d.save(f"{FORMAT}/01-dequant-1d/group-boundary")


def checkpoint_rows():
    d = Diagram(360, "Each checkpoint channel has its own packed K axis")
    describe(
        d,
        "Two channels have 16 packed bytes and two scale bytes each. Their second scale bytes differ.",
    )
    for i, (row, value, scale, result) in enumerate(
        ((0, "0x32", "0x3c", "0.75"), (1, "0x54", "0x01", "0.001953125"))
    ):
        y = 91 + 106 * i
        d.text(32, y + 8, f"Channel {row}", 20)
        d.cell(190, y, f"Bytes 0–7: {value}", BLUE, 234)
        d.cell(425, y, f"Bytes 8–15: {value}", GOLD, 211)
        d.cell(637, y, f"Second block scale: {scale}", GOLD, 290)
        d.text(
            190,
            y + 56,
            f"Lane 8 at one byte per lane writes W[{row}, 16] = {result}.",
            19,
        )
    d.text(32, 313, "K = 32. Each row has 16 packed bytes and two scale bytes.", 20)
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
    d.save(f"{FORMAT}/05-scale-reuse/decoder-traffic")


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
    d.save(f"{FORMAT}/scale-boundary")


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
    d.save(f"{BASE}/results/baselines/scalar-dequant/one-weight")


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
    d.save(f"{BASE}/results/baselines/fused-arithmetic/scale-ownership")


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
    d.save(f"{BASE}/results/baselines/fused-lut/lookup")


def decode_then_matmul():
    d = Diagram(273, "Two launches share a dense BF16 weight matrix")
    describe(
        d, "Decode checkpoint rows into W, then multiply A by a transposed view of W."
    )
    d.card(32, 96, 265, "Checkpoint rows", "Packed weights plus scales", BLUE)
    d.arrow(306, 143, 339, 143)
    d.card(350, 96, 260, "Decode", "Write BF16 W[2,32]", GOLD)
    d.arrow(617, 143, 650, 143)
    d.card(661, 96, 267, "BF16 matmul", "A[2,32] @ W.T[32,2]", TEAL)
    d.text(32, 222, "C[0,0] = W[0,16] = 0.75. C[1,0] = W[0,15] + W[0,16] = 1.25.", 19)
    d.save(f"{BASE}/02-dequant-matmul/decode-then-matmul")


def decoded_scale_reuse():
    d = Diagram(311, "One checkpoint scale feeds two LUT words")
    describe(d, "Lane 1 decodes channel 0, K weights 16–31, using one E4M3FN scale.")
    d.text(32, 75, "Lane 1 owns checkpoint channel 0, K group 1.", 21)
    d.card(32, 111, 260, "Scale [0,1]", "0x3c decodes to 1.5", GOLD)
    d.arrow(302, 155, 337, 155)
    d.card(348, 111, 273, "Packed bytes 8–11", "Decode K 16–23", BLUE)
    d.card(645, 111, 283, "Packed bytes 12–15", "Decode K 24–31", BLUE)
    d.text(32, 245, "Both LUT words reuse scale 1.5 and tensor multiplier 0.5.", 19)
    d.text(32, 276, "Write two eight-value BF16 spans to LDS for WMMA.", 19)
    d.save(f"{BASE}/03-fused-dequant-matmul/decoded-scale-reuse")


def reuse_across_m_tiles():
    d = Diagram(318, "A taller M tile reuses each decoded B slice across more rows")
    describe(
        d,
        "At M=128, two 64-row workgroups each decode the slice. One 128-row workgroup decodes it once.",
    )
    d.text(
        32, 76, "Follow weights for N=0–63 and K=0–31 in the Qwen down projection.", 20
    )
    d.text(32, 118, "64-row M tiles", 20)
    d.cell(215, 106, "Rows 0–63", BLUE, 337)
    d.cell(566, 106, "Rows 64–127", BLUE, 337)
    d.cell(215, 155, "Decode B for rows 0–63", GOLD, 337)
    d.cell(566, 155, "Decode B for rows 64–127", GOLD, 337)
    d.text(32, 222, "128-row M tile", 20)
    d.cell(215, 210, "Rows 0–127", TEAL, 688)
    d.cell(215, 259, "Decode B slice once and reuse it for all 128 rows", GOLD, 688)
    d.save(f"{BASE}/04-tune-matmul/reuse-across-m-tiles")


def b_lds_rows():
    d = Diagram(320, "Where does channel 1 start in B LDS?")
    describe(
        d, "At K32, the row pitch and the physical channel row determine the address."
    )
    d.text(
        32,
        72,
        "Follow logical channel 1 at K=0. Each BF16 value occupies two bytes.",
        20,
    )
    for i, (mode, placement, offset, color) in enumerate(
        [
            ("Baseline", "row 1 × pitch 32", "64 bytes", BLUE),
            ("Padding", "row 1 × pitch 40", "80 bytes", GOLD),
            ("Padding + swizzle", "row 4 × pitch 40", "320 bytes", TEAL),
        ]
    ):
        x = 32 + 300 * i
        d.text(x, 122, mode, 20)
        d.cell(x, 156, placement, color, 282)
        d.cell(x, 207, offset, color, 282)
    d.text(
        32, 278, "The publisher and WMMA fragment reader use the same physical row.", 18
    )
    d.save(f"{BASE}/05-lds-bank-conflicts/b-lds-rows")


def channel_pairs():
    d = Diagram(315, "Pair channels at the same K position")
    describe(
        d,
        "The low nibble still comes first. Its neighbor now belongs to the next channel.",
    )
    d.text(32, 80, "Checkpoint bytes", 20)
    d.cell(235, 65, "channel 0, K=0–1    0x22", BLUE, 340)
    d.cell(587, 65, "channel 1, K=0–1    0x44", GOLD, 340)
    d.text(32, 155, "Prepared bytes", 20)
    d.cell(235, 140, "K=0, channels 0–1    0x42", TEAL, 340)
    d.cell(587, 140, "K=1, channels 0–1    0x42", TEAL, 340)
    d.text(
        32,
        228,
        "Four bytes supply eight channels to one lane. Scale bytes follow channel order.",
        19,
    )
    d.text(
        32, 267, "The original FP32 tensor divisor is passed to the fused kernel.", 19
    )
    d.save(f"{BASE}/06-repacked-weights/channel-pairs")


def fixed_scale_lookup():
    d = Diagram(305, "Follow one weight through the fixed-scale lookup")
    describe(d, "Channel 0, K=16. A lane loads all 16 weights in this scale group.")
    d.card(32, 83, 258, "Eight packed bytes", "Low nibble 2 means 1.0.", BLUE)
    d.arrow(297, 127, 341, 127)
    d.card(350, 83, 253, "Scale byte 0x3c", "Row 60 uses scale 1.5.", GOLD)
    d.arrow(611, 127, 655, 127)
    d.card(665, 83, 263, "BF16 table entry 2", "1.0 × 1.5 ÷ 2 = 0.75", TEAL)
    d.text(
        32,
        209,
        "At load time, divisor 2 is folded into all 256 rows of eight magnitudes.",
        19,
    )
    d.text(
        32,
        253,
        "At inference, nibble signs and the lookup row produce the BF16 values staged in LDS.",
        18,
    )
    d.save(f"{BASE}/06-repacked-weights/fixed-scale-lookup")


def split_nibbles():
    d = Diagram(324, "Repack one K8 word without changing its codes")
    describe(
        d,
        "The checkpoint pairs adjacent K positions. Repacking places K0 through K3 "
        "in low nibbles and K4 through K7 in high nibbles.",
    )
    for x, title, step in ((32, "Checkpoint bytes", 1), (516, "Prepared bytes", 4)):
        d.text(x, 78, title, 21)
        for byte in range(4):
            low = 2 * byte if step == 1 else byte
            high = low + step
            left = x + 106 + byte * 77
            d.text(left + 9, 119, f"0x{high}{low}")
            for row, code in enumerate((low, high)):
                color = BLUE if code < 4 else GOLD
                d.cell(left, 153 + row * 47, f"K{code}", color, 77)
        d.text(x, 164, "Low bits")
        d.text(x, 211, "High bits")
    d.arrow(452, 196, 496, 196)
    d.text(32, 271, "Repeat for K8–K15. Both words still use one block scale.", 20)
    d.save(f"{RDNA3}/06-repacked-weights/split-nibbles")


def tiled_dequant():
    d = Diagram(416, "Follow channel 64, K64–79 from the checkpoint to BF16")
    describe(
        d,
        "At N65 and K80, block 3 selects tile (1,1). Lane 0 copies eight weight bytes "
        "and one scale byte, reads palette row 0x3c, and writes W[64,64:80].",
    )
    d.text(32, 70, "One 64-channel × K64 tile per block. Follow block 3, lane 0.", 20)
    d.card(
        32, 110, 418, "Checkpoint row 64", "packed[64,32:40], scales[64,4] = 0x3c", BLUE
    )
    d.arrow(459, 151, 494, 151)
    d.card(
        506,
        110,
        422,
        "Panel (1,1), local row 0",
        "packed[1,1,0,0:8], scales[1,1,0,0]",
        GOLD,
    )
    d.text(32, 212, "Byte 0x32 holds low code 2 at K64 and high code 3 at K65.", 19)
    d.card(
        32, 248, 418, "Palette row 0x3c", "Scale 1.5 and divisor 2 are folded in.", GOLD
    )
    d.arrow(459, 290, 494, 290)
    d.card(506, 248, 422, "Dense BF16 row 64", "W[64,64:66] = [0.75, 1.125]", TEAL)
    d.text(32, 373, "Lane 0 stores K64–79. Its neighbors skip out-of-bounds spans.", 19)
    d.save(f"{RDNA3}/07-dequant-lookup/tiled-dequant")


def scaled_bf16_word():
    d = Diagram(368, "Split nibbles keep each run of four weights in K order")
    describe(d, "Block 0, lane 1 reads channel 0, K16–31. Follow the first word.")
    for y, label, values, color in (
        (83, "Checkpoint bytes", ("0x10", "0x32", "0x54", "0x76"), BLUE),
        (137, "Prepared bytes", ("0x40", "0x51", "0x62", "0x73"), GOLD),
        (191, "Low-nibble K", ("16", "17", "18", "19"), TEAL),
        (245, "High-nibble K", ("20", "21", "22", "23"), TEAL),
    ):
        d.text(32, y + 9, label, 20)
        for slot, value in enumerate(values):
            d.cell(274 + 165 * slot, y, value, color, 155)
    d.text(32, 310, "At K19, code 3 selects magnitude 1.5 in palette row 0x3c.", 19)
    d.text(32, 337, "1.5 × 1.5 ÷ 2 = 1.125. The BF16 bytes are 0x90 and 0x3f.", 19)
    d.save(
        Path(__file__).resolve().parents[1]
        / "experiments/nvfp4-staging/standalone-scaled-bf16-lut/word-decode"
    )


def fp8_panels():
    d = Diagram(343, "Reorder the padded rows into four contiguous panels")
    describe(
        d, "Each cell holds 32 bytes. Follow the first two rows of the first N panel."
    )
    for y, label, entries in (
        (94, "Before transpose", [(0, 0), (0, 1), (1, 0), (1, 1)]),
        (198, "After copying", [(0, 0), (1, 0), (2, 0), (3, 0)]),
    ):
        d.text(32, y + 12, label, 19)
        for i, (row, tile) in enumerate(entries):
            x = 225 + i * 177
            d.cell(x, y, f"Row {row}, K{tile * 64}", GOLD if tile else TEAL, 171)
            d.text(x + 15, y + 52, f"Byte {32 * i}", 17)
    d.text(
        32,
        298,
        "Row 0, K64 moves from byte 32 to byte 2048, after all 64 rows of K0–63.",
        20,
    )
    d.save(
        "01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/format/07-repacked-weights/panels"
    )


def fp8_words():
    base = "01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/format"
    for lesson, title, left, right in [
        (
            "06-fp8-register-lut",
            "Look up eight signed FP8 bytes",
            "Low nibbles give 30 38 40 48",
            "High nibbles give b0 bc c4 cc",
        ),
        (
            "07-repacked-weights",
            "Pair K0 with K4 before lookup",
            "Split bytes are 41 d9 62 fb",
            "Low nibbles give 30 b0 38 bc",
        ),
    ]:
        d = Diagram(308, title)
        describe(
            d,
            "Follow lane 0 in row 0. Byte labels use hexadecimal in increasing memory order.",
        )
        d.card(32, 78, 435, "Checkpoint bytes 0–3", "91 b2 d4 f6", BLUE)
        d.card(493, 78, 435, "First step", left, TEAL)
        d.card(32, 192, 435, "Register order", right, GOLD)
        d.card(493, 192, 435, "Output bytes 0–7", "30 b0 38 bc 40 c4 48 cc", BLUE)
        d.save(f"{base}/{lesson}/fp8")

    d = Diagram(332, "One lane reads two K8 words from the same panel")
    describe(
        d, "Block (0, 0), lane 0. Read each row from left to right, in hexadecimal."
    )
    for x, title, word, regs in (
        (32, "Panel bytes 0–3", "41 d9 62 fb", ("30 b0 38 bc", "40 c4 48 cc")),
        (493, "Panel bytes 4–7", "50 c8 73 ea", ("00 80 3c b8", "44 c0 4c c8")),
    ):
        d.card(x, 78, 435, title, word, BLUE)
        for i, data in enumerate(regs):
            reg = (0 if x == 32 else 2) + i
            d.card(
                x + 222 * i, 181, 213, f"Register {reg}", data, TEAL if i == 0 else GOLD
            )
    d.text(32, 287, "One 128-bit store writes registers 0–3 to row 0, K0–15.", 20)
    d.save(f"{base}/08-dequant-lookup/fp8")


def nvfp4_scaling():
    base = "01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/format"
    for lesson, title, left, right, result in (
        (
            "09-scaled-dequant",
            "Scale each weight before the BF16 store",
            "16 copies of 1 × 0.5 = 0.5",
            "16 copies of 1 × 0.75 = 0.75",
            "Row 0 holds sixteen 0.5 values followed by sixteen 0.75 values.",
        ),
        (
            "10-fp8-wmma",
            "Scale each FP32 partial before adding it",
            "Dot product 16 × 0.5 = 8",
            "Dot product 16 × 0.75 = 12",
            "For an activation row of ones, C[0,0] = 8 + 12 = 20.",
        ),
    ):
        d = Diagram(343, title)
        describe(d, "Channel 0 has code 2 throughout. The tensor multiplier is 0.5.")
        d.card(32, 78, 435, "K0–15    •    scale byte 0x38", "1 × 0.5 = 0.5", BLUE)
        d.card(493, 78, 435, "K16–31    •    scale byte 0x3c", "1.5 × 0.5 = 0.75", GOLD)
        d.card(32, 183, 435, "Group 0", left, TEAL)
        d.card(493, 183, 435, "Group 1", right, TEAL)
        d.text(32, 294, result, 20)
        d.save(f"{base}/{lesson}/scaling")


if __name__ == "__main__":
    nvfp4_scaling()
    fp8_panels()
    fp8_words()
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
    decode_then_matmul()
    decoded_scale_reuse()
    reuse_across_m_tiles()
    b_lds_rows()
    channel_pairs()
    fixed_scale_lookup()
    split_nibbles()
    tiled_dequant()
    scaled_bf16_word()
