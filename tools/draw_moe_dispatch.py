"""Draw the two integration exercises and their one-slot replay examples."""

from draw_lesson_visuals import BLUE, GOLD, GRAY, PURPLE, TEAL, Diagram
from draw_nvfp4_moe import row, three

BF = "01-gpu-programming/15-bf16-moe/07-integrated-dispatch"
NV = "01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/11-integrated-dispatch"


def mixed(path, title, expert, start, before, after, note):
    d = Diagram(518, title)
    d.text(32, 71, "Choose once before capture", 20)
    three(
        d,
        108,
        [
            ("316 tokens", "8 slots per token", BLUE),
            ("Config.MIXED", "One captured graph", PURPLE),
            ("2,528 route IDs", "GPU reads live counts", BLUE),
        ],
    )
    d.text(
        32,
        224,
        f"Follow expert {expert} from sorted row {start}. Only token 4, slot 3 changes.",
        20,
    )
    row(
        d,
        263,
        ["Route 35", "Descriptor", "Work for this expert", "All experts"],
        [GRAY] * 4,
        17,
        height=38,
    )
    for y, values in [(308, before), (383, after)]:
        for i, (key, value) in enumerate(values):
            x = 32 + 224 * i
            d.box(x, y, 220, 68, [BLUE, GOLD, TEAL, PURPLE][i])
            d.text(x + 10, y + 9, key, 18)
            d.text(x + 10, y + 37, value, 16)
    d.text(32, 478, note, 18)
    d.save(f"{path}/switch")


def bf16():
    mixed(
        BF,
        "BF16 · A 17th row moves the tile to grouped WMMA",
        98,
        924,
        [
            ("Recorded", "ID 225"),
            ("tiles[84]", "16 rows"),
            ("Fused", "Activation in LDS"),
            ("168 fused tiles", "43 grouped tiles"),
        ],
        [
            ("Edited", "ID 98"),
            ("tiles[84]", "17 rows"),
            ("Grouped", "Two projections"),
            ("167 fused tiles", "44 grouped tiles"),
        ],
        "Both runs have 211 tiles. The live row count decides which workgroup writes the result.",
    )
    d = Diagram(396, "BF16 · Token 1 reads contributions from routes 2 and 3")
    d.text(
        32,
        70,
        "Route 3 selects expert 0. Follow the only hidden channel, starting at x[1, 0] = 2.",
    )
    three(
        d,
        112,
        [
            ("Gate 2   ·   Up 4", "BF16 SiLU = 1.7578125", BLUE),
            ("Activation 7.03125", "Down weight = 1", TEAL),
            ("Slot 1   ×   0.75", "BF16 result = 5.28125", GOLD),
        ],
    )
    row(
        d, 228, ["IDs [1, 0]", "0 + 5.28125", "out[1, 0] = 5.28125"], [BLUE, GOLD, TEAL]
    )
    row(
        d, 282, ["IDs [1, −1]", "0 + skipped slot", "out[1, 0] = 0"], [BLUE, GRAY, TEAL]
    )
    d.text(
        32,
        351,
        "Masking route 3 leaves five valid slots. The reducer skips the stale contribution.",
    )
    d.save(f"{BF}/result")


def nvfp4():
    mixed(
        NV,
        "NVFP4 · Five rows switch gate/up from dots to WMMA",
        28,
        154,
        [
            ("Recorded", "ID 225"),
            ("light[11]", "4 rows"),
            ("Dot gate", "WMMA down"),
            ("95 dot tiles", "195 WMMA gate tiles"),
        ],
        [
            ("Edited", "ID 28"),
            ("tiles[13]", "5 rows"),
            ("WMMA gate", "WMMA down"),
            ("94 dot tiles", "196 WMMA gate tiles"),
        ],
        "Both gate lists write one activation table. The same down grid processes all 290 tiles.",
    )
    d = Diagram(396, "NVFP4 · Token 0 combines two slots at output channel 5")
    d.text(
        32,
        70,
        "Both experts read x[0, 163] = 2. Only intermediate channel 3 contributes.",
    )
    d.card(32, 112, 276, "Gate 1   ·   Up 4", "Activation = 2.921875", BLUE)
    d.card(340, 112, 276, "Slot 0   ·   expert 2", "−2.921875 × 0.75", GOLD)
    d.card(648, 112, 276, "Slot 1   ·   expert 0", "+2.921875 × 0.25", PURPLE)
    row(
        d,
        228,
        ["IDs [2, 0]", "−2.1875 + 0.73046875", "out[0, 5] = −1.453125"],
        [BLUE, GOLD, TEAL],
    )
    row(
        d,
        282,
        ["IDs [−1, 0]", "Only slot 1 contributes", "out[0, 5] = 0.73046875"],
        [BLUE, GRAY, TEAL],
    )
    d.text(
        32,
        351,
        "Each slot rounds to BF16. The token sum uses FP32 and rounds once more to BF16.",
    )
    d.save(f"{NV}/result")


if __name__ == "__main__":
    bf16()
    nvfp4()
