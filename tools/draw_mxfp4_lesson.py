"""Draw MXFP4 block scales, decode paths, and lane ownership."""

from pathlib import Path

from draw_lesson_visuals import BLUE, GOLD, TEAL, Diagram
from draw_wave_tiles import describe, down_arrow

BASE = "01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16"
FORMAT = "01-gpu-programming/14-quantized-matmul/mxfp4/format"


def block_scales():
    d = Diagram(400, "One scale per 32 weights along a channel")
    describe(d, "W has 3 channels and 64 K positions. Its scale matrix has shape (3, 2).")
    d.text(32, 70, "W has shape (3, 64). Each cell shows an E8M0 byte and its multiplier.", 21)
    d.text(310, 120, "K positions 0–31", 21)
    d.text(585, 120, "K positions 32–63", 21)
    rows = (("128 to 2", "129 to 4"), ("127 to 1", "126 to 0.5"), ("126 to 0.5", "125 to 0.25"))
    for channel, scales in enumerate(rows):
        y = 157 + 57 * channel
        d.text(32, y + 7, f"Channel {channel}", 22)
        for group, scale in enumerate(scales):
            d.cell(300 + group * 275, y, scale, GOLD if channel == 1 else BLUE, 220)
    d.text(32, 339, "In channel 1, code 0x1 gives 0.5 in group 0 and 0.25 in group 1.", 21)
    d.save(f"{FORMAT}/block-scales")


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
    d.save(f"{BASE}/02-dequant-matmul/dequant-then-matmul")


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
    d.save(f"{BASE}/03-fused-dequant-matmul/register-lookup")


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
    d.save(f"{FORMAT}/03-register-lut/word-ownership")


def lut_scale_reuse():
    d = Diagram(480, "One lane owns all four words in a scale group")
    describe(
        d,
        "Inside a selected tile, scale slot 1 covers K slots 32 through 63. "
        "The register LUT assigns the four words to lanes 4 through 7. "
        "The scale-reuse decoder assigns all four to lane 1, which loads the "
        "scale once. The words start at packed byte offsets 16, 20, 24, and 28.",
    )
    d.text(32, 70, "Follow scale slot 1 within one selected tile.", 22)
    d.text(32, 127, "Register LUT", 20)
    for word in range(4):
        d.cell(234 + word * 174, 118, f"Lane {word + 4}", BLUE, 174)
    d.text(32, 182, "Scale reuse", 20)
    d.box(234, 173, 693, 43, GOLD)
    d.text(244, 182, "Lane 1 loads scale slot 1 once", 20)

    rows = (
        ("Word in group", [str(word) for word in range(4)], GOLD),
        (
            "Packed byte offsets",
            [f"{16 + 4 * word}–{19 + 4 * word}" for word in range(4)],
            BLUE,
        ),
        (
            "Decoded K slots",
            [f"{32 + 8 * word}–{39 + 8 * word}" for word in range(4)],
            TEAL,
        ),
    )
    for row, (label, values, color) in enumerate(rows):
        y = 250 + row * 52
        d.text(32, y + 9, label, 20)
        for word, value in enumerate(values):
            d.cell(234 + word * 174, y, value, color, 174)
    d.text(
        32, 427, "Every word runs the eight-weight lookup with the same exponent.", 21
    )
    d.save(f"{FORMAT}/05-scale-reuse/scale-group-ownership")


def reuse_across_m_tiles():
    d = Diagram(365, "Taller M tiles share the MXFP4 decode")
    describe(
        d,
        "At M = 512, thirty-two 16-row workgroups decode the same B slice. "
        "Two 256-row workgroups each decode it once for their own rows.",
    )
    d.text(32, 70, "Qwen down at M = 512. Follow channels 0–63 and K positions 32–63.", 20)
    d.text(32, 113, "16 M rows per workgroup, one wave32", 21)
    for x, rows in ((32, "Rows 0–15"), (256, "Rows 16–31"), (704, "Rows 496–511")):
        d.cell(x, 146, rows, BLUE, 224)
    d.text(575, 154, "…", 22)
    d.text(32, 199, "32 decodes of this slice across M", 20)

    d.text(32, 239, "256 M rows per workgroup, 2 × 4 wave32s", 21)
    d.cell(32, 272, "Rows 0–255", TEAL, 448)
    d.cell(480, 272, "Rows 256–511", TEAL, 448)
    d.text(32, 325, "2 decodes of this slice across M", 20)
    d.save(f"{BASE}/04-tune-matmul/reuse-across-m-tiles")


def decode_between_wmma():
    d = Diagram(330, "Decode the next B stage between WMMA steps")
    describe(
        d,
        "Lane 0 decodes two next-stage words into registers. Current-stage WMMA "
        "reads the current LDS tile. After the reader barrier the lane publishes both words to LDS.",
    )
    d.text(32, 70, "Stage 0 is in LDS. The packed inputs for stage 1 are in registers.", 20)
    d.text(32, 111, "Follow lane 0 in the 32 × 64 × 32 tile with four wave32s.", 20)
    cards = (
        ("WMMA step 0", "Current K = 0–15", BLUE),
        ("Decode next slot 0", "Channel 0, K = 32–39", GOLD),
        ("WMMA step 1", "Current K = 16–31", BLUE),
        ("Decode next slot 1", "Channel 32, K = 32–39", GOLD),
    )
    for i, (title, detail, color) in enumerate(cards):
        x = 32 + 227 * i
        d.card(x, 151, 212, title, detail, color)
        if i < len(cards) - 1:
            d.arrow(x + 213, 195, x + 226, 195)
    d.text(32, 255, "Wait for current LDS readers, then write both decoded words into the B tile.", 20)
    d.text(32, 292, "The publication barrier makes stage 1 visible to the next WMMA steps.", 20)
    archive = Path(__file__).resolve().parents[1] / "experiments/mxfp4-w4a16-optimization/interleave-dequant"
    d.save(archive / "decode-between-wmma")


def lds_bank_groups():
    d = Diagram(430, "K32 padding and row swizzling spread 16-byte words")
    describe(
        d,
        "Padding a B row to 40 BF16 values spreads fragment reads. The logical "
        "store rows 0 and 1 map to physical rows 0 and 4.",
    )
    d.text(32, 70, "Each cell shows the first of four banks touched by one lane's 16-byte word.", 20)
    rows = (
        ("Lane", tuple(range(8)), BLUE),
        ("Unpadded B read", (0, 16, 0, 16, 0, 16, 0, 16), GOLD),
        ("Swizzled B read", (0, 16, 8, 24, 20, 4, 28, 12), TEAL),
        ("Padded B store", (0, 4, 8, 12, 20, 24, 28, 0), GOLD),
        ("Swizzled B store", tuple(range(0, 32, 4)), TEAL),
    )
    for row, (label, values, color) in enumerate(rows):
        y = 115 + row * 51
        d.text(32, y + 8, label, 19)
        for lane, value in enumerate(values):
            d.cell(310 + lane * 77, y, value, color, 72)
    d.text(32, 392, "Lane 4 stores channel 1, K=0–7, in physical row 4 at byte 320.", 20)
    d.save(f"{BASE}/05-lds-bank-conflicts/lds-bank-groups")


def repacked_words():
    d = Diagram(380, "One eight-weight word per channel at K = 32")
    describe(d, "Channel 1 uses four bytes at offset 64 in the checkpoint and 1076 "
             "after transposing and splitting the nibbles. Lane 1 reads one prepared word.")
    d.text(32, 68, "N = 67 channels, K = 96 weights per channel. Cells show byte offsets.", 20)
    for lane in range(4):
        x = 300 + 151 * lane
        d.text(x + 12, 120, f"Channel {lane}", 18)
        d.cell(x, 166, 16 + 48 * lane, GOLD if lane == 1 else BLUE, 140)
        d.cell(x, 237, 1072 + 4 * lane, GOLD if lane == 1 else TEAL, 140)
    d.text(32, 174, "Checkpoint word start", 20)
    d.text(32, 245, "Repacked word start", 20)
    d.text(32, 312, "Lane 1 reads [32, 68, 49, 68]. Its E8M0 scale is at byte 68 in the scale buffer.", 19)
    d.save(f"{BASE}/06-repacked-weights/word-major")


def double_buffered_lds():
    d = Diagram(378, "Three K tiles alternate between two LDS slots")
    describe(
        d,
        "Follow the first workgroup of the 33 by 67 by 96 matmul. "
        "Each slot carries one 32 by 32 activation tile and one 64 by 32 weight tile.",
    )
    d.text(32, 72, "Prime slot 0 with K positions 0–31 before entering the loop.", 20)
    rows = (
        ("Compute", ("K = 0–31", "K = 32–63", "K = 64–95"), BLUE),
        ("Read LDS slot", ("0", "1", "0"), GOLD),
        ("Publish next to", ("slot 1", "slot 0", "drain"), TEAL),
    )
    for index, (label, values, color) in enumerate(rows):
        y = 125 + index * 55
        d.text(32, y + 9, label, 20)
        for column, value in enumerate(values):
            d.cell(274 + column * 210, y, value, color, 196)
    d.text(32, 300, "Wait after each publication before consuming the new slot.", 19)
    d.text(32, 333, "Each padded slot uses 2,560 bytes for A and 5,120 bytes for B.", 19)
    d.save(f"{BASE}/07-double-buffered-lds/layout")


def paired_k_staging():
    d = Diagram(377, "Lane 3 reads two K words in one eight-byte copy")
    describe(d, "Byte offsets 24 to 31 contain two words for channels 24 to 31. "
             "Channel 27 is the high nibble in the second byte of each word.")
    d.text(32, 71, "Wave 0, 64-channel packing, first 32-row K stage", 21)
    d.text(32, 125, "K position", 20)
    d.cell(217, 118, "0", BLUE, 331)
    d.cell(557, 118, "4", TEAL, 331)
    d.text(32, 177, "Byte offset", 20)
    d.text(32, 229, "Packed hex", 20)
    for byte, value in enumerate(("67", "45", "23", "01", "10", "32", "54", "76")):
        x = 217 + 85 * byte
        color = BLUE if byte < 4 else TEAL
        d.cell(x, 170, 24 + byte, color, 76)
        d.cell(x, 222, value, GOLD if byte in (1, 5) else color, 76)
    d.text(32, 290, "Channel 27 reads codes 4 and 3. Scale byte 128 doubles both values.", 21)
    d.text(32, 329, "BF16 values 4 and 3 reach LDS rows 0 and 4. Their dot product with (1, 1) is 7.", 20)
    archive = Path(__file__).resolve().parents[1] / "experiments/mxfp4-w4a16-optimization/paired-k-b-staging"
    d.save(archive / "paired-words")


def rdna4_fragments():
    d = Diagram(330, "One RDNA 4 wave supplies a 16 × 16 FP8 weight tile")
    describe(d, "Lanes 0 and 16 read the same channel at adjacent eight-weight K slices.")
    d.text(32, 66, "Trace channel 0 of the first K16 tile. Both words hold unscaled E2M1 values.", 20)
    d.card(32, 113, 425, "Lane 0 reads packed bytes 0–3", "Decode K = 0–7 into eight E4M3FN bytes.", BLUE)
    d.card(483, 113, 442, "Lane 16 reads packed bytes 4–7", "Decode K = 8–15 into eight E4M3FN bytes.", TEAL)
    d.text(32, 232, "Each lane supplies two 32-bit operand registers. Lanes 1 and 17 supply channel 1.", 20)
    d.text(32, 274, "The next K16 step completes the K32 partial. Scale byte 126 halves its FP32 sum.", 20)
    d.save("01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/fp8-fragments")


def rdna4_lane_word():
    d = Diagram(382, "Eight checkpoint nibbles feed two WMMA operand registers")
    describe(d, "Channel zero, K positions zero through seven. Split each prepared byte into its low and high nibble.")
    d.text(32, 64, "Channel 0, K = 0–7. Each cell shows one byte in hexadecimal.", 20)
    for y, label, values, color in (
        (132, "Checkpoint bytes", ("10", "32", "54", "76"), BLUE),
        (187, "Prepared bytes", ("40", "51", "62", "73"), GOLD),
        (242, "Low nibble to register 0", ("0", "1", "2", "3"), TEAL),
        (297, "High nibble to register 1", ("4", "5", "6", "7"), TEAL),
    ):
        d.text(32, y+6, label, 20)
        for i, value in enumerate(values):
            d.cell(380+i*125, y, value, color, 105)
    d.text(32, 347, "Each nibble selects one signed FP8 value. The two registers belong to lane 0.", 18)
    d.save("01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/08-split-nibble-decode/lane-word")



def rdna4_feed_stages():
    """Show the storage coordinates or bytes changed by each feed lesson."""
    base = "01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8"
    figures = [
        ("07-wmma-lane-weights", "A 16-channel panel places neighboring lanes in neighboring words",
         "First K16 tile in panel zero. Each slot is one 32-bit word.",
         [("Word slot", ["0", "1", "16", "17"]), ("Output channel", ["0", "1", "0", "1"]), ("K positions", ["0–7", "0–7", "8–15", "8–15"])],
         "K16 starts at slot 32. The four checkpoint bytes inside each word retain their order."),
        ("09-fragment-lds", "One padded LDS tile feeds a K16 WMMA step",
         "Each LDS slot holds eight decoded bytes. Follow channel zero across the two half-waves.",
         [("Lane", ["0", "1", "16", "17"]), ("64-bit LDS slot", ["0", "1", "17", "18"]), ("K positions", ["0–7", "0–7", "8–15", "8–15"])],
         "Slots 16 and 33 are padding. The next K16 step starts at slot 34."),
        ("10-folded-scales", "Two K32 groups share one channel reference",
         "For scale bytes 117 and 125 the reference byte is 112. Follow FP4 code 1, magnitude 0.5.",
         [("K32 group", ["first", "second"]), ("Relative shift", ["117 − 112 = 5", "125 − 112 = 13"]), ("Exact E5M2 value", ["16", "4096"])],
         "Multiplying the FP32 sum by 2⁻¹⁵ restores each group’s original contribution."),
        ("11-register-magnitudes", "Add one exponent increment to each E5M2 magnitude byte",
         "Follow the high word. Bytes below are in increasing magnitude order.",
         [("Magnitude", ["2", "3", "4", "6"]), ("E5M2 byte", ["40", "42", "44", "46"]), ("After shift +1", ["44", "46", "48", "4A"])],
         "One 32-bit addition adds 0x04 to each byte. The low word also preserves zero."),
        ("12-panel-waves", "Two waves cover the same four N16 panels",
         "Each column below is a 16-column output panel. Cells identify the owning wave.",
         [("N16 panel", ["0", "1", "2", "3"]), ("Interleaved", ["wave 0", "wave 1", "wave 0", "wave 1"]), ("Adjacent", ["wave 0", "wave 0", "wave 1", "wave 1"])],
         "Ownership sets each wave’s WMMA reads, accumulator slots and output stores."),
        ("13-double-buffered-lds", "Alternate the decoded B tile between two LDS slots",
         "One group covers 64 rows and 32 channels. Each K tile contains 256 inputs.",
         [("Compute", ["K tile 0", "K tile 1", "K tile 2", "K tile 3"]), ("Read LDS slot", ["0", "1", "0", "1"]), ("Publish next to", ["slot 1", "slot 0", "slot 1", "drain"])],
         "Each publication ends with a barrier before the waves consume that slot."),
    ]
    for folder, title, intro, rows, summary in figures:
        d = Diagram(338, title)
        describe(d, intro)
        d.text(32, 71, intro, 18)
        for idx, (label, values) in enumerate(rows):
            y = 117 + 55 * idx
            d.text(32, y + 10, label, 20)
            width = 636 // len(values)
            for col, value in enumerate(values):
                d.cell(275 + col * width, y, value, (BLUE, GOLD, TEAL)[idx], width - 8)
        d.text(32, 298, summary, 18)
        d.save(f"{base}/{folder}/layout")


def scaled_bf16_lut():
    d = Diagram(352, "From one checkpoint word to eight BF16 weights")
    describe(d, "Block 0, lane 1 reads scale byte 126 for W[0, 32:64].")
    d.text(32, 70, "Block 0, lane 1 · W[0, 32:40] · E8M0 byte 126 gives 0.5", 21)
    rows = (
        ("Checkpoint bytes", ("0x10", "0x32", "0x54", "0x76"), BLUE),
        ("Split-nibble bytes", ("0x40", "0x51", "0x62", "0x73"), GOLD),
        ("BF16 values", ("0", "0.25", "0.5", "0.75", "1", "1.5", "2", "3"), TEAL),
    )
    for index, (label, values, color) in enumerate(rows):
        y = (113, 180, 281)[index]
        d.text(32, y + 9, label, 20)
        width = 640 // len(values)
        for column, value in enumerate(values):
            d.cell(258 + column * width, y, value, color, width - 6)
    d.text(258, 230, "Low nibbles give K32–35. High nibbles give K36–39.", 18)
    d.save(f"{FORMAT}/06-scaled-bf16-lut/word-decode")


if __name__ == "__main__":
    rdna4_feed_stages()
    rdna4_lane_word()
    rdna4_fragments()
    paired_k_staging()
    block_scales()
    unfused_decode()
    draw()
    register_lookup()
    lut_word_ownership()
    lut_scale_reuse()
    scaled_bf16_lut()
    reuse_across_m_tiles()
    decode_between_wmma()
    lds_bank_groups()
    repacked_words()
    double_buffered_lds()
