"""Draw the NVFP4 routed-expert examples and save matching SVG and PNG files."""

from draw_lesson_visuals import BLUE, GOLD, GRAY, PURPLE, TEAL, Diagram

ROOT = "01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16"


def row(d, y, items, colors, size=18, x=32, width=896, height=47):
    """Lay out equally spaced, color-coded cells in one row."""
    cell = width / len(items)
    for i, (text, color) in enumerate(zip(items, colors, strict=True)):
        left = x + cell * i
        d.box(left, y, cell - 4, height, color)
        d.text(left + 10, y + (height - size) // 2, text, size)


def three(d, y, cards):
    for i, (title, text, color) in enumerate(cards):
        x = 32 + 308 * i
        d.card(x, y, 276, title, text, color)
        if i < 2:
            d.arrow(x + 280, y + 44, x + 303, y + 44)


def routed():
    d = Diagram(446, "Route 0 goes to expert 2 and returns to slot 0")
    d.text(
        32, 69, "Token-major route IDs. The router picks two experts for each token."
    )
    row(
        d,
        107,
        [
            "r0     token 0 · slot 0",
            "r1     token 0 · slot 1",
            "r2     token 1 · slot 0",
            "r3     token 1 · slot 1",
        ],
        [GOLD, BLUE, BLUE, PURPLE],
    )
    row(
        d,
        159,
        [
            "Expert 2    × 0.75",
            "Expert 0    × 0.25",
            "Expert 0    × 0.50",
            "Expert 1    × 0.50",
        ],
        [GOLD, BLUE, BLUE, PURPLE],
    )
    d.text(
        32,
        230,
        "Expert-major tiles. The two routes for expert 0 can arrive in either order.",
    )
    three(
        d,
        270,
        [
            ("Expert 0", "Rows 0 and 1   ·   r1, r2", BLUE),
            ("Expert 1", "Row 2   ·   r3", PURPLE),
            ("Expert 2", "Row 3   ·   r0", GOLD),
        ],
    )
    d.text(
        32,
        386,
        "Down restores route 0. At channel 5 its weighted contribution is −2.1875.",
        20,
    )
    d.save(f"{ROOT}/01-routed-wmma/routes")


def windows():
    d = Diagram(436, "One window reads four weight groups for gate channel 3")
    d.text(
        32,
        69,
        "Expert 2, gate row 3. Each column below covers eight bytes and one scale.",
    )
    colors = [BLUE, BLUE, GOLD, BLUE]
    row(d, 110, [f"K = {128 + 16 * i} to {143 + 16 * i}" for i in range(4)], colors)
    row(d, 162, [f"Bytes {64 + 8 * i} to {71 + 8 * i}" for i in range(4)], colors)
    row(d, 214, [f"Scale {8 + i}   ·   step {i}" for i in range(4)], colors)
    three(
        d,
        294,
        [
            ("Window 2", "Groups 8 through 11", BLUE),
            ("Step 2", "Group 10 starts at K160", GOLD),
            ("K index 163", "Byte 81   ·   high nibble", TEAL),
        ],
    )
    d.save(f"{ROOT}/02-wide-loads/window")


def tables():
    d = Diagram(440, "Six banks cover two projections and three experts")
    d.text(
        32, 69, "Each bank has 256 rows. Key 56 is scale byte 0x38, which means 1.0."
    )
    row(
        d,
        108,
        ["0   Gate/up · E0", "1   Gate/up · E1", "2   Gate/up · E2"],
        [GRAY, GRAY, GOLD],
    )
    row(d, 160, ["3   Down · E0", "4   Down · E1", "5   Down · E2"], [GRAY, GRAY, TEAL])
    d.text(
        32,
        236,
        "Bank 2, key 56. The global multiplier 0.5 is already included in all eight BF16 values.",
    )
    colors = [BLUE, BLUE, GOLD, BLUE, BLUE, BLUE, TEAL, BLUE]
    row(d, 276, [f"Code {n}" for n in range(8)], colors, 17)
    row(d, 328, ["0", "0.25", "0.5", "0.75", "1", "1.5", "2", "3"], colors, 19)
    d.text(32, 396, "Code 2 supplies gate weight 0.5. Code 6 supplies up weight 2.")
    d.save(f"{ROOT}/03-expert-palettes/banks")


def halves():
    d = Diagram(432, "Lanes 3 and 19 load different parts of the same gate row")
    d.text(
        32,
        69,
        "Both lanes own column 3. The wave covers K = 0 through 255 in two windows.",
    )
    row(d, 116, ["Before exchange", "Lane 3", "Lane 19"], [GRAY, BLUE, GOLD])
    row(
        d,
        168,
        [
            "Global loads",
            "Bytes 0–63   ·   scales 0–7",
            "Bytes 64–127   ·   scales 8–15",
        ],
        [GRAY, BLUE, GOLD],
        17,
    )
    d.text(
        32,
        245,
        "XOR with 16 exchanges packed words and scale bytes between the two lanes.",
    )
    row(d, 284, ["WMMA steps 0–7", "Local window 0", "From lane 3"], [GRAY, BLUE, BLUE])
    row(
        d,
        336,
        ["WMMA steps 8–15", "From lane 19", "Local window 1"],
        [GRAY, GOLD, GOLD],
    )
    d.save(f"{ROOT}/04-half-wave-loads/lanes")


def dots():
    d = Diagram(437, "Four lanes reduce gate column 3 in the 256-wide example")
    d.text(
        32,
        69,
        "Each lane reads 64 K values. Lane 14 owns K index 163, the only nonzero input.",
    )
    colors = [BLUE, BLUE, GOLD, BLUE]
    row(d, 112, [f"Lane {i + 12}" for i in range(4)], colors)
    row(d, 164, [f"K = {64 * i} to {64 * i + 63}" for i in range(4)], colors)
    row(d, 216, ["Partial 0", "Partial 0", "Partial 2 × 0.5 = 1", "Partial 0"], colors)
    three(
        d,
        294,
        [
            ("XOR 1", "Pairs sum to 0 and 1", BLUE),
            ("XOR 2", "Every lane has 1", TEAL),
            ("Lane 12", "Writes the activation", PURPLE),
        ],
    )
    d.save(f"{ROOT}/decode/05-packed-dots/reduction")


def bands():
    d = Diagram(439, "Two WMMA row bands use one decoded weight fragment")
    d.text(
        32,
        69,
        "Repeat the two tokens 21 times. Expert 2 gets 21 routes starting at sorted row 63.",
    )
    row(d, 110, ["Local row", "0–15", "16–20", "21–31"], [GRAY, BLUE, GOLD, GRAY])
    row(
        d,
        162,
        ["Source", "Rows 63–78", "Rows 79–83", "Repeat row 83"],
        [GRAY, BLUE, GOLD, GRAY],
    )
    row(
        d,
        214,
        ["Store", "16 live rows", "5 live rows", "Masked"],
        [GRAY, BLUE, GOLD, GRAY],
    )
    three(
        d,
        294,
        [
            ("Lane 19", "Row index 3 in a band", BLUE),
            ("Band 1", "16 + 3 = local row 19", GOLD),
            ("Sorted row 82", "Activation = 2.921875", TEAL),
        ],
    )
    d.save(f"{ROOT}/prefil/05-row-reuse/bands")


def live():
    d = Diagram(456, "Only the first tile of an expert builds its two banks")
    d.text(
        32,
        69,
        "The four input routes produce three tiles. Gate/up and down each get one workgroup per tile.",
    )
    colors = [GRAY, BLUE, PURPLE, GOLD]
    row(d, 108, ["Tile index", "0", "1", "2"], colors)
    row(d, 160, ["Expert", "0", "1", "2"], colors)
    row(d, 212, ["Previous expert", "0   ·   clamped", "0", "1"], colors)
    row(d, 264, ["Banks to write", "0 and 3", "1 and 4", "2 and 5"], colors)
    d.text(
        32,
        341,
        "Tile 0 always writes. A later tile writes only when its expert changes.",
        20,
    )
    d.text(
        32, 388, "If expert 0 also owned tile 1, that tile would skip banks 0 and 3."
    )
    d.save(f"{ROOT}/decode/small/06-live-palettes/live")


def lists():
    d = Diagram(449, "The same 21 sorted rows feed two different grids")
    d.text(
        32,
        69,
        "After 21 repeats, expert 2 owns rows 63 through 83. No activation is copied between lists.",
    )
    d.text(32, 113, "Gate/up   ·   four rows per packed-dot tile", 20)
    row(
        d,
        151,
        ["63–66", "67–70", "71–74", "75–78", "79–82", "83"],
        [BLUE] * 4 + [GOLD, GOLD],
    )
    d.text(32, 233, "Down   ·   sixteen rows per WMMA tile", 20)
    row(d, 274, ["63–78   ·   16 live"], [BLUE], x=32, width=896 * 4 / 6)
    row(d, 274, ["79–83   ·   5 live"], [GOLD], x=32 + 896 * 4 / 6, width=896 * 2 / 6)
    d.text(
        32,
        354,
        "Expert 2 contributes 21 rows, 2 down tiles and 6 gate tiles to the prefix sum.",
        20,
    )
    d.text(32, 397, "21 + 2 × 2,048 + 6 × 2,097,152 = 12,587,029")
    d.save(f"{ROOT}/decode/batched/06-projection-tiles/lists")


def shared():
    d = Diagram(496, "A workgroup stages one 64 × 64 × 64 tile in LDS")
    d.text(
        32, 69, "Expert 2 gets 35 rows. Four threads cooperate on each 64-value K row."
    )
    row(
        d,
        112,
        ["Thread 12", "Thread 13", "Thread 14", "Thread 15"],
        [BLUE, BLUE, GOLD, BLUE],
    )
    row(
        d,
        164,
        ["K128–143", "K144–159", "K160–175", "K176–191"],
        [BLUE, BLUE, GOLD, BLUE],
    )
    d.text(
        32,
        238,
        "Thread 14 stages row 3, then row 35. Each LDS row has 64 values and 8 padding slots.",
    )
    d.text(32, 282, "Four waves read the stage after the workgroup barrier.", 20)
    row(d, 323, ["WMMA output", "Columns 0–31", "Columns 32–63"], [GRAY, BLUE, BLUE])
    row(
        d,
        375,
        ["Rows 0–31", "Wave 0   ·   full", "Wave 1   ·   full"],
        [TEAL, TEAL, TEAL],
    )
    row(
        d,
        427,
        ["Rows 32–63", "Wave 2   ·   3 live rows", "Wave 3   ·   3 live rows"],
        [GOLD, GOLD, GOLD],
    )
    d.save(f"{ROOT}/prefil/06-shared-stage/stage")


def direct():
    d = Diagram(444, "One wave group can look up its own route")
    d.text(
        32,
        69,
        "With two tokens there are four routes and three experts. Index the banks by expert.",
    )
    row(
        d, 108, ["Route 0", "Route 1", "Route 2", "Route 3"], [GOLD, BLUE, BLUE, PURPLE]
    )
    row(
        d,
        160,
        ["Bank 2   ·   E2", "Bank 0   ·   E0", "Bank 0   ·   E0", "Bank 1   ·   E1"],
        [GOLD, BLUE, BLUE, PURPLE],
    )
    d.text(
        32, 238, "Keep only token 0. Two routes need fewer banks than three experts."
    )
    row(d, 281, ["Route 0   ·   E2", "Route 1   ·   E0"], [GOLD, BLUE])
    row(
        d,
        333,
        ["Bank 0   ·   multiplier g1[2]", "Bank 1   ·   multiplier g1[0]"],
        [GOLD, BLUE],
    )
    d.text(32, 402, "Down uses the same local bank numbers in the second plane.")
    d.save(f"{ROOT}/decode/small/07-direct-routes/routes")


def strips():
    d = Diagram(451, "Visit the same 64 columns on all routes before moving on")
    d.text(
        32,
        69,
        "Four Qwen tokens select 32 routes. Each gate wave produces one output column.",
    )
    colors = [GRAY, GOLD, BLUE, PURPLE]
    row(d, 109, ["Gate columns", "Route 0", "Route 1", "Route 31"], colors)
    row(d, 161, ["0–63", "Blocks 0–63", "Blocks 64–127", "Blocks 1984–2047"], colors)
    row(d, 213, ["64–127", "2048–2111", "2112–2175", "4032–4095"], colors)
    d.text(32, 290, "Block 2115 is the fourth block of the second strip on route 1.")
    three(
        d,
        330,
        [
            ("Band 33", "2115 // 64 = 33", GRAY),
            ("Route 1", "33 modulo 32 = 1", BLUE),
            ("Column 67", "1 × 64 + 3 = 67", TEAL),
        ],
    )
    d.save(f"{ROOT}/decode/small/08-column-strips/strips")


def down_reads():
    d = Diagram(437, "Four 128-bit buffer reads fill a packed down window")
    d.text(
        32,
        69,
        "Row 5 of expert 2. Lane 5 reads the first 64 bytes, lane 21 reads the next 64.",
    )
    colors = [GOLD, BLUE, BLUE, BLUE]
    row(d, 112, [f"Part {i}" for i in range(4)], colors)
    row(d, 164, [f"Bytes {16 * i}–{16 * i + 15}" for i in range(4)], colors)
    row(d, 216, [f"Scales {2 * i} and {2 * i + 1}" for i in range(4)], colors)
    three(
        d,
        294,
        [
            ("Byte 1", "High code C   ·   K = 3", GOLD),
            ("Scale 0", "1.0 × 0.5", PURPLE),
            ("Down weight", "−2 × 0.5 = −1", TEAL),
        ],
    )
    d.save(f"{ROOT}/decode/batched/07-buffer-down/bytes")


def classes():
    d = Diagram(460, "Live expert counts decide which projection grid runs")
    d.text(
        32,
        69,
        "Repeat the two tokens three times. One prefix places the twelve routes in sorted order.",
    )
    colors = [GRAY, BLUE, PURPLE, GOLD]
    row(d, 109, ["Expert", "0", "1", "2"], colors)
    row(d, 161, ["Sorted rows", "0–5", "6–8", "9–11"], colors)
    row(d, 213, ["Live count", "6", "3", "3"], colors)
    row(d, 265, ["List", "WMMA tile 0", "Dot tile 0", "Dot tile 1"], colors)
    d.text(
        32,
        345,
        "Each list runs both projections. The two lists write disjoint route slots.",
        20,
    )
    d.text(
        32,
        397,
        "The reducer reads the original slots. Token 0, channel 5 still gives −1.453125.",
    )
    d.save(f"{ROOT}/decode/batched/08-counted-experts/lists")


def row_reads():
    d = Diagram(434, "Split each K16 activation into two 16-byte reads")
    d.text(
        32,
        69,
        "Lane 19, band 1. Expert 2 starts at row 63, so local row 19 uses sorted row 82.",
    )
    row(
        d,
        112,
        ["Part 0   ·   eight BF16 elements", "Part 1   ·   eight BF16 elements"],
        [GOLD, BLUE],
    )
    row(
        d,
        164,
        ["K160–167   ·   bytes 320–335", "K168–175   ·   bytes 336–351"],
        [GOLD, BLUE],
    )
    row(
        d, 216, ["K163   ·   element 3 in part 0", "Zero in this example"], [GOLD, BLUE]
    )
    three(
        d,
        294,
        [
            ("Read", "2 × 128 bits", GOLD),
            ("Register row", "16 BF16 elements", PURPLE),
            ("WMMA", "Two bands share B", TEAL),
        ],
    )
    d.save(f"{ROOT}/prefil/medium/06-buffer-loads/split")


def records():
    d = Diagram(443, "Keep each four-word lookup record together")
    d.text(
        32,
        69,
        "Thread 14 in gate/up buffers two gate records and two up records per K stage.",
    )
    colors = [BLUE, BLUE, GOLD, GOLD]
    row(
        d,
        112,
        [
            "Item 0   ·   gate",
            "Item 1   ·   gate",
            "Item 2   ·   up",
            "Item 3   ·   up",
        ],
        colors,
    )
    row(d, 164, ["Column 3", "Column 35", "Column 3", "Column 35"], colors)
    row(d, 216, ["Words 0–3", "Words 4–7", "Words 8–11", "Words 12–15"], colors)
    d.text(
        32, 292, "Item 3 stores its first high-byte word at slot 3 × 4 + 2 = 14.", 20
    )
    row(
        d,
        339,
        [
            "12   ·   low 0–3",
            "13   ·   low 4–7",
            "14   ·   high 0–3",
            "15   ·   high 4–7",
        ],
        [GRAY, GRAY, GOLD, GRAY],
    )
    d.save(f"{ROOT}/prefil/07-buffer-stage/records")


def union():
    d = Diagram(477, "Join the two lists at the input of the down grid")
    d.text(
        32,
        69,
        "The two gate grids write one compact activation. The list boundary is total[0] = 1.",
    )
    colors = [GRAY, BLUE, PURPLE, GOLD]
    row(d, 109, ["Gate path", "WMMA", "Dots", "Dots"], colors)
    row(d, 161, ["Descriptor", "tiles[0]", "light[0]", "light[1]"], colors)
    row(d, 213, ["Activated rows", "0–5", "6–8", "9–11"], colors)
    row(d, 265, ["Down tile", "0", "1", "2"], colors)
    three(
        d,
        350,
        [
            ("Down tile 2", "2 >= 1, use light", GOLD),
            ("Local index 1", "2 − 1 = 1", PURPLE),
            ("Expert 2", "First row 9, length 3", TEAL),
        ],
    )
    d.save(f"{ROOT}/decode/batched/09-common-down/union")


def asym():
    d = Diagram(489, "Use 96 rows for gate and up, then 64 rows for down")
    d.text(
        32,
        69,
        "Count 260 routes once. Expert 2 starts at sorted row 195 in both projections.",
    )
    colors = [GRAY, BLUE, PURPLE, GOLD]
    row(d, 109, ["Expert", "0", "1", "2"], colors)
    row(d, 161, ["Live rows", "130", "65", "65"], colors)
    row(d, 213, ["Gate lengths", "96 + 34", "65", "65"], colors)
    row(d, 265, ["Down lengths", "64 + 64 + 2", "64 + 1", "64 + 1"], colors)
    three(
        d,
        350,
        [
            ("Gate tile 3", "Rows 195–259", GOLD),
            ("Compact activation", "65 rows, no padding", TEAL),
            ("Down tiles 5 and 6", "195–258 and 259", BLUE),
        ],
    )
    d.save(f"{ROOT}/prefil/08-gate-rows/sizes")


def active():
    d = Diagram(464, "Keep all waves at the barriers, skip empty row bands")
    d.text(
        32,
        69,
        "The second gate tile of expert 0 starts at row 96. Only 34 rows are live.",
    )
    colors = [GRAY, BLUE, GOLD]
    row(d, 109, ["Gate workgroup", "Columns 0–31", "Columns 32–63"], colors)
    row(
        d,
        161,
        ["Local rows 0–47", "Wave 0    ·    34 rows", "Wave 1    ·    34 rows"],
        [GRAY, TEAL, TEAL],
    )
    row(
        d,
        213,
        ["Local rows 48–95", "Wave 2    ·    0 rows", "Wave 3    ·    0 rows"],
        [GRAY, GRAY, GRAY],
    )
    d.text(
        32,
        291,
        "Waves 2 and 3 help fill LDS. Neither wave needs a matrix instruction for this tile.",
        20,
    )
    three(
        d,
        338,
        [
            ("All four waves", "Stage and synchronize", BLUE),
            ("Waves 0 and 1", "Run gate and up", TEAL),
            ("All four waves", "Reach the next barrier", GOLD),
        ],
    )
    d.save(f"{ROOT}/prefil/09-active-waves/waves")


def tails():
    d = Diagram(489, "Keep the full down tiles and split off the short remainders")
    d.text(
        32,
        69,
        "Each expert contributes at most one descriptor to the 32-row down list.",
    )
    colors = [GRAY, BLUE, PURPLE, GOLD]
    row(d, 109, ["Expert", "0", "1", "2"], colors)
    row(d, 161, ["Count", "130", "65", "65"], colors)
    row(d, 213, ["Main down rows", "0–63 and 64–127", "130–193", "195–258"], colors)
    row(d, 265, ["Short down rows", "128–129", "194", "259"], colors)
    three(
        d,
        350,
        [
            ("Tile 2 in short list", "Expert 2, first 259", GOLD),
            ("One row", "activated[259, 3]", BLUE),
            ("Original slot", "parts[sorted_ids[259]]", TEAL),
        ],
    )
    d.save(f"{ROOT}/prefil/10-down-tails/tails")


if __name__ == "__main__":
    routed()
    windows()
    tables()
    halves()
    dots()
    bands()
    live()
    lists()
    shared()
    direct()
    strips()
    down_reads()
    classes()
    row_reads()
    records()
    asym()
    union()
    active()
    tails()
