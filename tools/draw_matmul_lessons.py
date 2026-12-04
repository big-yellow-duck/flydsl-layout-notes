"""Reproduce the BF16 matmul lesson SVG/PNG pairs (requires Pillow)."""


from draw_divide_comparison import COLORS, Figure
from draw_lesson_visuals import Diagram
from draw_wave_tiles import describe

BASE = "01-gpu-programming/13-matmul"
BLUE, TEAL, GOLD, PURPLE = COLORS


def strip(fig, y, values, highlight=1):
    for i, value in enumerate(values):
        fig.cell(64 + i * 52, y, value, GOLD if i == highlight else BLUE, 52)


def naive():
    f = Figure(510, "00 - One thread computes one BF16 output")
    f.text(
        32,
        66,
        "A, B, C: (1024,1024). Zoom: first 16 K positions; cells are INPUT VALUES.",
    )
    f.text(32, 112, "A row 0: A[0,k], k increases to the right")
    strip(f, 148, [k % 5 - 2 for k in range(16)])
    f.text(32, 218, "B column 1: B[k,1], k increases to the right")
    strip(f, 254, [(k * 1024 + 1) % 7 - 3 for k in range(16)])
    f.text(
        32,
        326,
        "First 16 pairs contribute 4. The full dot product uses all 1,024 pairs.",
        22,
    )
    f.text(
        32, 373, "Block (0,0), thread 1 owns C[0,1]. Output offset = 0 * 1024 + 1 = 1."
    )
    f.text(32, 418, "BF16 loads -> FP32 multiplication and accumulation -> BF16 store")
    f.text(
        32,
        460,
        "Gold marks k=1: (-1) * 0 = 0. This is a tile zoom of the 1024 x 1024 workload.",
        17,
    )
    f.save(f"{BASE}/00-naive/dot-product")


def naive_views():
    f = Diagram(740, "00 - Native views select a block, then one thread's dot product")
    f.text(
        32, 66, "Fixed workload: A, B, C are 1024 x 1024. Labels below are view SHAPES."
    )
    f.card(32, 112, 410, "a_global_view", "(1024,1024), strides (1024,1)", BLUE)
    f.card(515, 112, 410, "b_global_view", "(1024,1024), strides (1024,1)", TEAL)
    f.text(32, 225, "flat_divide(a_global_view, (16,K))", 20)
    f.text(515, 225, "flat_divide(b_global_view, (K,16))", 20)
    f.card(32, 268, 410, "a_tiled_view", "(16,1024,64,1)", BLUE)
    f.card(515, 268, 410, "b_tiled_view", "(1024,16,1,64)", TEAL)
    f.text(32, 380, "Select tile row 2, column 0", 19)
    f.text(515, 380, "Select tile row 0, column 1", 19)
    f.card(
        32, 422, 410, "a_block_view: (16,1024)", "Global A rows 32..47; all K", BLUE
    )
    f.card(
        515,
        422,
        410,
        "b_block_view: (1024,16)",
        "All K; global B columns 16..31",
        TEAL,
    )
    f.text(
        32, 537, "Thread 17 -> local coordinate (1,1) in the 16 x 16 thread layout.", 20
    )
    f.text(
        32,
        580,
        "a_row: shape 1024, stride 1. b_column: shape 1024, stride 1024.",
        18,
    )
    f.box(32, 625, 893, 75, GOLD)
    f.text(48, 638, "Reduce A[33,k] * B[k,17] for k=0..1023, then store C[33,17].", 19)
    f.text(
        48,
        670,
        "c_block_view[1,1] carries the selected block base; output offset = 33809.",
        17,
    )
    f.save(f"{BASE}/00-naive/view-hierarchy")


def naive_block_windows():
    f = Diagram(560, "Step 1 - One block selects matching windows from A, B, and C")
    f.text(
        32,
        66,
        "Block (x,y)=(1,2): output tile row 2, tile column 1. Full matrices: 1024 x 1024.",
        18,
    )
    f.text(
        32,
        105,
        "Each cell below represents a 16 x 16 tile. Only tile rows/columns 0..3 are shown.",
        17,
    )
    for x, title, mode in [
        (32, "A: a_global_view", "A"),
        (350, "B: b_global_view", "B"),
        (668, "C: c_global_view", "C"),
    ]:
        f.text(x, 150, title, 19)
        for col in range(4):
            f.text(x + 38 + col * 50, 188, str(col), 16)
        for row in range(4):
            f.text(x, 228 + row * 47, str(row), 16)
            for col in range(4):
                selected = (
                    row == 2
                    if mode == "A"
                    else col == 1
                    if mode == "B"
                    else (row, col) == (2, 1)
                )
                color = BLUE if mode == "A" else TEAL if mode == "B" else GOLD
                f.cell(
                    x + 25 + col * 50,
                    217 + row * 47,
                    "*" if selected else "",
                    color if selected else "#ffffff",
                    50,
                )
    f.text(32, 425, "A: rows 32..47, all K", 18)
    f.text(350, 425, "B: all K, columns 16..31", 18)
    f.text(668, 425, "C: rows 32..47, cols 16..31", 17)
    f.text(
        32,
        477,
        "The blue and green bands each span all 1024 K positions; these cells are a visual zoom.",
        17,
    )
    f.text(
        32, 515, "A window: 16 x 1024. B window: 1024 x 16. Output window: 16 x 16.", 18
    )
    f.save(f"{BASE}/00-naive/block-windows")


def naive_flat_modes():
    f = Diagram(590, "Steps 2-3 - Four modes become one selected two-dimensional view")
    f.text(32, 66, "c_tiled_view = flat_divide(c_global_view, (16,16))", 21)
    labels = ["local row", "local column", "tile row", "tile column"]
    for i, (label, extent, coord) in enumerate(
        zip(labels, [16, 16, 64, 64], ["None", "None", "2", "1"])
    ):
        x = 32 + i * 230
        f.box(x, 123, 207, 107, BLUE if i < 2 else GOLD)
        f.text(x + 12, 136, label, 20)
        f.text(x + 12, 179, f"extent {extent}", 19)
        f.box(x, 270, 207, 73, BLUE if i < 2 else GOLD)
        f.text(x + 12, 283, coord, 23)
        f.text(x + 12, 316, "keep this mode" if i < 2 else "fix this tile", 15)
    f.text(32, 382, "c_block_view = slice(c_tiled_view, (None, None, 2, 1))", 21)
    f.card(
        32,
        438,
        893,
        "Result: shape (16,16), strides (1024,1)",
        "Two None entries keep local coordinates; fixed tile coordinates select the base.",
        TEAL,
    )
    f.text(
        32,
        550,
        "A smaller view still uses the original matrix row stride. No data has been copied.",
        17,
    )
    f.save(f"{BASE}/00-naive/flat-modes")


def naive_thread_map():
    f = Diagram(580, "Steps 4-5 - Thread 17 owns local output coordinate (1,1)")
    f.text(32, 66, "thread_layout = make_ordered_layout((16,16), (1,0))", 21)
    f.text(
        32,
        107,
        "Cells contain THREAD IDS. Local columns run left to right; local rows run downward.",
        17,
    )
    for col in range(16):
        f.text(90 + col * 52, 148, str(col), 14)
    for row in range(4):
        f.text(32, 190 + row * 47, f"r{row}", 17)
        for col in range(16):
            f.cell(
                80 + col * 52,
                179 + row * 47,
                row * 16 + col,
                GOLD if (row, col) == (1, 1) else BLUE,
                52,
            )
    f.text(
        32, 388, "Rows 0..3 shown; the complete layout has 16 rows and 256 threads.", 17
    )
    f.text(32, 430, "idx2crd(17, thread_layout) -> (1,1)", 23)
    f.text(
        32,
        477,
        "Local row 1 selects a_row; local column 1 selects b_column.",
        19,
    )
    f.text(32, 522, "Block (1,2): global output = (32+1,16+1) = (33,17).", 21)
    f.save(f"{BASE}/00-naive/thread-map")


def naive_scalar_steps():
    f = Diagram(
        650, "Step 6 - Match one A value and one B value at each inner position"
    )
    f.text(
        32,
        66,
        "Block (1,2), thread 17: A row 33 and B column 17. Cells contain VALUES.",
        18,
    )
    inner_values = list(range(6))
    left = [(33 * 1024 + i) % 5 - 2 for i in inner_values]
    right = [(i * 1024 + 17) % 7 - 3 for i in inner_values]
    products = [a * b for a, b in zip(left, right)]
    partial = []
    for product in products:
        partial.append((partial[-1] if partial else 0) + product)
    for col, inner in enumerate(inner_values):
        f.text(285 + col * 100, 118, f"inner={inner}", 16)
    for row, (label, values, color) in enumerate(
        [
            ("a_row[inner]", left, BLUE),
            ("b_column[inner]", right, TEAL),
            ("a_value * b_value", products, GOLD),
            ("c_accum (FP32)", partial, PURPLE),
        ]
    ):
        y = 158 + row * 80
        f.text(32, y + 10, label, 18)
        for col, value in enumerate(values):
            f.cell(280 + col * 100, y, value, color, 90)
    f.text(32, 492, "After inner=5, accumulator=-3. Keep going through inner=1023.", 20)
    result = sum(
        ((33 * 1024 + i) % 5 - 2) * ((i * 1024 + 17) % 7 - 3) for i in range(1024)
    )
    f.text(
        32,
        536,
        f"Final accumulator={result}; convert once to BF16 and store c_block_view[(1,1)].",
        18,
    )
    f.text(
        32,
        585,
        "a_row strides by 1 element; b_column strides by 1024 elements.",
        18,
    )
    f.save(f"{BASE}/00-naive/scalar-steps")


def coalesced():
    f = Figure(530, "01 - Change thread ownership to change neighboring accesses")
    f.text(32, 66, "A 16 x 16 block tile. Labels are THREAD IDS, not matrix values.")
    f.text(32, 113, "Alternative: row = tid % 16, column = tid // 16")
    for r in range(2):
        for c in range(8):
            f.cell(64 + c * 100, 151 + r * 47, r + c * 16, BLUE, 100)
    f.text(32, 265, "Supplied: row = tid // 16, column = tid % 16")
    for r in range(2):
        for c in range(8):
            f.cell(64 + c * 100, 303 + r * 47, r * 16 + c, TEAL, 100)
    f.text(32, 416, "At fixed k, lanes 0..15 read B[k,0..15]: adjacent BF16 elements.")
    f.text(
        32,
        459,
        "Shown: rows 0..1 and columns 0..7. Both kernels cover the full 16 x 16 tile.",
        17,
    )
    f.save(f"{BASE}/01-coalesced-access/thread-order")


def registers():
    f = Diagram(550, "02 - Reuse one B value across four output rows")
    f.text(32, 66, "64 threads per block; thread 1 owns rows 0,1,2,3 at column 1.")
    f.card(32, 120, 260, "Load B[k,1] once", "One FP32 register value", TEAL)
    for row in range(4):
        y = 235 + row * 61
        f.box(32, y, 255, 45, BLUE)
        f.text(44, y + 10, f"Load A[{row},k]", 19)
        f.arrow(297, y + 22, 350, y + 22)
        f.box(365, y, 550, 45, GOLD)
        f.text(380, y + 10, f"acc[{row}] += A[{row},k] * B[k,1]", 19)
    f.text(
        32,
        505,
        "Four FP32 accumulators survive across K. Convert each final result to BF16.",
        17,
    )
    f.save(f"{BASE}/02-register-tiling/register-reuse")


def shared():
    f = Diagram(570, "03 - Stage a K tile once, then share it within the block")
    f.text(32, 66, "Each K step covers 16 columns of A and 16 rows of B.")
    f.card(32, 119, 410, "A block: 16 x 16 BF16", "512 bytes in global memory", BLUE)
    f.card(515, 119, 410, "B block: 16 x 16 BF16", "512 bytes in global memory", TEAL)
    f.text(195, 228, "stage to LDS", 17)
    f.text(678, 228, "stage to LDS", 17)
    f.box(32, 270, 893, 65, GOLD)
    f.text(
        48,
        282,
        "LDS: 1,024 bytes total. Thread t loads offsets t, t+64, t+128, t+192.",
        18,
    )
    f.box(32, 365, 893, 65, PURPLE)
    f.text(
        48,
        379,
        "Barrier -> consume 16 K values -> barrier -> overwrite for next K tile",
        19,
    )
    f.text(
        32,
        466,
        "Thread 1 still updates C[0..3,1]; ownership is unchanged from lesson 02.",
    )
    f.text(
        32,
        511,
        "The second barrier protects readers from early writes by another wave.",
        18,
    )
    f.save(f"{BASE}/03-shared-memory/lds-staging")


def matrix():
    f = Diagram(650, "05 - Within each wave: one 16 x 16 WMMA result")
    f.text(
        32, 66, "gfx11 BF16 WMMA: 32 lanes cooperate on a 16 x 16 x 16 multiplication."
    )
    f.card(32, 115, 410, "A operand view: (M,K)", "LDS strides (32,1)", BLUE)
    f.card(515, 115, 410, "B operand view: (N,K)", "LDS strides (1,32)", TEAL)
    f.text(
        32,
        227,
        "Per 16-wide K slice: both lane halves load 16 replicated BF16 values.",
        18,
    )
    f.text(32, 270, "C ownership: column = lane % 16; row = 2 * slot + lane // 16", 20)
    for row in range(4):
        f.text(32, 322 + row * 47, f"r{row}", 17)
        for col in range(8):
            lane = col + (row % 2) * 16
            f.cell(
                85 + col * 100,
                311 + row * 47,
                f"L{lane}",
                GOLD if col == 1 else PURPLE,
                100,
            )
    f.text(
        32,
        523,
        "Shown within one wave: rows 0..3, columns 0..7. Labels are LANES.",
        17,
    )
    f.text(
        32,
        562,
        "Lane 1 owns rows 0,2,...,14 at column 1: eight FP32 accumulator slots.",
        18,
    )
    f.text(
        32,
        603,
        "Replicated inputs are intentional; every output still has a unique writer.",
        18,
    )
    f.save(f"{BASE}/05-matrix-instructions/wave-fragments")


def register_thread_windows():
    f = Diagram(630, "02 - A thread selects a 4 x 1 output window with native division")
    f.text(
        32,
        66,
        "Block (1,2), thread 17: thread_coordinate=(1,1) in a (4,16) thread layout.",
        18,
    )
    f.text(32, 112, "c_thread_tiled_view = flat_divide(c_block_view, (4,1))", 21)
    f.text(
        32,
        154,
        "Shape (4,1,4,16): (local row, local column, row group, column group)",
        18,
    )
    f.text(32, 199, "slice(..., (None,None,1,1)) -> c_thread_view: shape (4,1)", 20)
    f.text(
        32,
        244,
        "Crop of output block: local rows 4..7, columns 0..7. Labels are local coordinates.",
        17,
    )
    for r in range(4):
        for c in range(8):
            f.cell(
                64 + c * 103,
                285 + r * 47,
                f"({r + 4},{c})",
                GOLD if c == 1 else BLUE,
                103,
            )
    f.text(
        32,
        510,
        "Four slots -> global C rows 36..39 at column 17. Output row stride stays 1024.",
        18,
    )
    f.text(
        32,
        554,
        "a_thread_view: (4,1024); b_column: 1024. One B value updates four sums.",
        17,
    )
    f.save(f"{BASE}/02-register-tiling/thread-windows")


def staged_k_windows():
    f = Diagram(
        700, "03 - Select matching K windows, then copy into separate LDS storage"
    )
    f.text(
        32,
        66,
        "Block (1,2), tile_k=2. All tiled global views have shape (16,16,64,64).",
        18,
    )
    f.card(
        32, 114, 410, "a_block_view: (16,16)", "slice(a, (None,None,2,2))", BLUE
    )
    f.card(
        515,
        114,
        410,
        "b_block_view: (16,16)",
        "slice(b, (None,None,2,1))",
        TEAL,
    )
    f.text(32, 233, "A: rows 32..47, K 32..47", 18)
    f.text(515, 233, "B: K 32..47, columns 16..31", 18)
    f.text(
        32,
        279,
        "Global windows retain row stride 1024. Each LDS view has row stride 16.",
        18,
    )
    f.box(32, 327, 893, 102, GOLD)
    f.text(48, 340, "copy_coordinate = idx2crd(tid + load_slot*64, copy_layout)", 20)
    f.text(48, 380, "shared_view[copy_coordinate] = block_view[copy_coordinate]", 20)
    f.text(
        32,
        462,
        "Thread 17, load_slot=0 -> (1,1): copy A[33,33] and B[33,17] into LDS.",
        18,
    )
    f.box(32, 510, 893, 77, PURPLE)
    f.text(
        48,
        522,
        "Barrier -> compute from LDS -> barrier -> select the next K windows",
        20,
    )
    f.text(
        48,
        557,
        "The views select data; scalar assignments perform the actual transfers.",
        17,
    )
    f.text(
        32,
        625,
        "Four-row register ownership is unchanged. Repeat tile_k=0..63; store once at the end.",
        17,
    )
    f.save(f"{BASE}/03-shared-memory/k-windows")


def mma_native_views():
    f = Diagram(
        790, "05 - Keep native block windows; let WMMA define register ownership"
    )
    f.text(
        32,
        66,
        "Four wave32 groups (128 threads) cover a 32 x 32 output block.",
        17,
    )
    f.card(32, 113, 410, "a_block_view: (32,32)", "Global strides (1024,1)", BLUE)
    f.card(515, 113, 410, "b_block_view: (32,32)", "Global strides (1024,1)", TEAL)
    f.text(
        32,
        229,
        "UniversalCopy128b: global -> register fragment -> LDS, eight BF16 per thread.",
        19,
    )
    f.card(32, 276, 410, "a_lds_view: (32,32)", "LDS strides (32,1)", BLUE)
    f.card(515, 276, 410, "b_lds_view: (32,32)", "LDS strides (32,1)", TEAL)
    f.text(32, 391, "MMA operand views: A (M,K):(32,1), B (N,K):(1,32).", 20)
    f.text(
        32,
        434,
        "b_mma_view reinterprets the existing LDS storage; it does not transpose data.",
        17,
    )
    f.box(32, 483, 893, 82, GOLD)
    f.text(
        48,
        496,
        "make_tiled_copy_A/B -> partition_S + retile -> fx.copy into fragments",
        19,
    )
    f.text(
        48,
        532,
        "fx.gemm(atom, c_accum, a_r_tile, b_r_tile, c_accum)",
        18,
    )
    f.text(
        32,
        601,
        "A/B: 32 BF16 values per thread; two 16-wide K updates per stage.",
        19,
    )
    f.text(
        32,
        645,
        "C: eight unique FP32 outputs per lane; convert only after all 32 K tiles.",
        19,
    )
    f.text(
        32,
        694,
        "The C copy plan stores through c_block_view, retaining its global row stride 1024.",
        17,
    )
    f.text(
        32,
        739,
        "The staging copy layout and WMMA fragment layout serve different ownership rules.",
        17,
    )
    f.save(f"{BASE}/05-matrix-instructions/native-mma-views")


def tiled_mma_waves():
    f = Diagram(690, "05 - Four wave32 groups cover one 32 x 32 output tile")
    f.text(32, 66, "Atom: 16x16x16. Atom layout: (2,2,1):(1,2,0). No permutation.", 19)
    f.text(32, 110, "Wave ID = wave_m + 2*wave_n; each wave has 32 lanes.", 19)
    for wave_n in range(2):
        for wave_m in range(2):
            wave = wave_m + 2 * wave_n
            f.card(
                32 + wave_n * 483,
                165 + wave_m * 145,
                410,
                f"Wave {wave}: threads {32 * wave}..{32 * wave + 31}",
                f"Rows {16 * wave_m}..{16 * wave_m + 15}, cols {16 * wave_n}..{16 * wave_n + 15}",
                BLUE if wave_n == 0 else TEAL,
            )
    f.text(
        32, 461, "Coordinates are local output rows/columns in the 32 x 32 block.", 19
    )
    f.box(32, 510, 893, 82, GOLD)
    f.text(
        48,
        522,
        "BLOCK_K = 32: each wave updates its tile for K=0..15, then K=16..31.",
        18,
    )
    f.text(
        48,
        558,
        "The K repetition adds operand values; it does not add wave groups.",
        18,
    )
    f.text(
        32,
        632,
        "128 threads x eight FP32 accumulator slots = 1024 unique output positions.",
        18,
    )
    f.save(f"{BASE}/05-matrix-instructions/tiled-mma-waves")


def column_major_b():
    f = Diagram(650, "01 - Column-major B makes a single thread's K walk contiguous")
    f.text(
        32,
        66,
        "Cells show STORAGE OFFSETS, not values. Crop: B inner=0..3, column=0..3.",
        18,
    )
    f.text(32, 115, "Row-major B: strides (1024,1)", 21)
    f.text(515, 115, "Column-major B: strides (1,1024)", 21)
    for row in range(4):
        for col in range(4):
            color = GOLD if col == 1 else BLUE
            f.cell(32 + col * 104, 169 + row * 47, row * 1024 + col, color, 104)
            f.cell(515 + col * 104, 169 + row * 47, row + col * 1024, color, 104)
    f.text(32, 389, "Down column 1: +1024 per K step", 18)
    f.text(515, 389, "Down column 1: +1 per K step", 18)
    f.text(32, 442, "Block (1,2), thread 17: A row 33 and B column 17.", 21)
    f.text(
        32, 487, "A row offsets: 33792,33793,...  B column offsets: 17408,17409,...", 19
    )
    f.text(
        32,
        534,
        "At fixed inner, neighboring output-column lanes still read B addresses +1024 apart.",
        17,
    )
    f.text(
        32,
        581,
        "This is contiguous K access per thread; wave-wide coalescing needs a different mapping.",
        17,
    )
    f.save(f"{BASE}/01-coalesced-access/b-column-major")


def vectorized_copy():
    f = Figure(650, "04 - Copy eight BF16 values per thread with UniversalCopy128b")
    f.text(32, 70, "Copy tile: 32 x 64. Full input tile: 64 x 64. Block: 256 threads.")
    f.text(
        32,
        112,
        "Thread 9 = copy row 1, chunk 1. Cells show LOCAL COLUMN COORDINATES.",
        18,
    )
    for row, y in [(1, 180), (33, 290)]:
        f.text(32, y + 10, f"row {row}")
        for col in range(16):
            f.cell(140 + col * 48, y, col, GOLD if col >= 8 else BLUE, 48)
        f.text(
            140, y + 52, "Columns 16..63 omitted. Other threads copy those chunks.", 17
        )
    f.text(32, 390, "One gold chunk = 8 BF16 x 2 bytes = 16 bytes = 128 bits.")
    f.text(32, 434, "Global row-major -> registers -> row-major LDS for both A and B")
    f.text(32, 478, "Local (1,8): global relative offset 1032; LDS relative offset 72.")
    f.text(
        32, 522, "256 threads x 2 row repetitions x 8 values = 4096 elements per input."
    )
    f.text(
        32,
        566,
        "Compute ownership is separate: thread 9 owns output rows 0..3, cols 36..39.",
        18,
    )
    f.text(
        32,
        610,
        "Compute: four strided A rows + four contiguous B columns; reuse each four times.",
        18,
    )
    f.save(f"{BASE}/04-vectorized-copy/copy-ownership")


def lds_swizzle():
    f = Diagram(850, "06 - Change A's LDS placement; keep logical coordinates")
    f.text(32, 66, "A tile: 64x64 BF16. Trace fixed k=2 across rows r=0..7.", 20)
    f.text(
        32,
        108,
        "e = element offset; bank = (2*e // 4) % 32 for 32 four-byte banks.",
        18,
    )
    titles = ["Packed: stride 64", "Swizzle<3,3,3>", "Padded: stride 72"]
    colors = [BLUE, GOLD, TEAL]
    for column, title in enumerate(titles):
        x = 32 + 304 * column
        f.box(x, 170, 285, 425, colors[column])
        f.text(x + 12, 184, title, 21)
        f.text(x + 12, 225, "Row   element e   bank", 17)
        for row in range(8):
            packed = row * 64 + 2
            offset = [packed, packed ^ ((packed & 0x1C0) >> 3), row * 72 + 2][column]
            f.text(
                x + 12,
                274 + row * 39,
                f"r{row}       {offset:3}        {offset // 2 % 32:2}",
                18,
            )
    f.text(
        32,
        635,
        "Row 2, k=2: packed e=130 -> XOR 16 -> swizzled e=146 -> byte 292 -> bank 9.",
        18,
    )
    f.text(
        32,
        681,
        "The swizzle preserves low three bits: eight-BF16 staging chunks stay contiguous.",
        18,
    )
    f.box(32, 727, 893, 75, PURPLE)
    f.text(
        48,
        739,
        "This is an address sketch, not a measured conflict rate for a GPU instruction.",
        18,
    )
    f.text(
        48,
        773,
        "Use the complete kernel's LDS counters, generated ISA, and separate timing.",
        18,
    )
    f.save(f"{BASE}/06-lds-swizzle/lds-bank-map")


def interleaved_loads():
    f = Diagram(880, "07 - Prefetch the next global tile while consuming current LDS")
    f.text(
        32,
        66,
        "Fixed: 64x64x64 block tile, four wave32 groups, padded A, 17408 LDS bytes.",
        18,
    )
    f.text(
        32,
        111,
        "Rows show program order and buffer contents, not measured cycle durations.",
        18,
    )
    f.card(
        32,
        164,
        893,
        "Prologue: load tile 0 -> staging registers -> LDS -> ready barrier",
        "LDS holds tile 0. Its staging registers may now be reused for tile 1.",
        BLUE,
    )
    f.text(32, 288, "Steady-state iteration t (t = 0..14):", 21)
    steps = [
        (
            "1. Load global tile t+1",
            "Private staging registers receive the next A/B chunks.",
            TEAL,
        ),
        (
            "2. Read LDS tile t; compute four K=16 slices",
            "Compute uses current operand fragments, separate from staging registers.",
            GOLD,
        ),
        (
            "3. Reader barrier; publish prefetched tile t+1",
            "After every wave finishes reading: staging registers -> the same LDS buffers.",
            PURPLE,
        ),
        (
            "4. Ready barrier",
            "Every wave may now read tile t+1; the next iteration can prefetch t+2.",
            BLUE,
        ),
    ]
    for index, (title, detail, color) in enumerate(steps):
        f.card(32, 330 + index * 104, 893, title, detail, color)
    f.card(
        32,
        762,
        893,
        "Drain: consume tile 15, then convert and store the output",
        "No tile 16 load. With one K tile, the steady-state loop has zero iterations.",
        GOLD,
    )
    f.save(f"{BASE}/07-interleaved-loads/load-compute-schedule")


def buffer_access():
    d = Diagram(700, "07a - Buffer global transfers; retain the shared staging plan")
    d.text(
        32,
        66,
        "Fixed: 64x64x64 tile, 128 threads, padded A, one LDS tile per operand.",
        18,
    )
    d.card(
        32,
        120,
        893,
        "Global A/B/C -> make_buffer_tensor -> row-major views",
        "Resource wrapping describes access; it allocates no new matrix and loads no values.",
        BLUE,
    )
    d.card(
        32,
        235,
        893,
        "BufferCopy128b: global A/B -> private staging registers",
        "One shared (16,8) thread plan; eight BF16 values per group, four row groups.",
        GOLD,
    )
    d.card(
        32,
        350,
        893,
        "UniversalCopy128b: staging registers -> ordinary LDS views",
        "A stride 72, B stride 64. Keep the reader and ready barriers.",
        TEAL,
    )
    d.card(
        32,
        465,
        893,
        "Four K=16 steps -> WMMA -> FP32 accumulators -> BF16",
        "BufferCopy16b stores through the same instruction-derived C ownership.",
        PURPLE,
    )
    d.text(
        32,
        602,
        "Next: derive independent A and B staging plans without changing this schedule.",
        18,
    )
    d.save(f"{BASE}/07a-buffer-access/buffer-staging")


def operand_staging():
    d = Diagram(810, "07b - Derive A and B staging plans independently")
    d.text(
        32,
        66,
        "Fixed: 64x64x64 tile, 128 threads, padded A, one LDS tile per operand.",
        18,
    )
    d.card(
        32,
        120,
        893,
        "Global A/B: row-major buffer views, stride 1024",
        "BufferCopy128b -> staging registers -> UniversalCopy128b -> LDS",
        BLUE,
    )
    d.card(
        32,
        235,
        893,
        "A plan: contiguous K=64; 64/8=8 chunks per row",
        "128/8=16 thread rows. Thread 17: row 2, K columns 8..15.",
        GOLD,
    )
    d.card(
        32,
        350,
        893,
        "B plan: contiguous N=64; 64/8=8 chunks per row",
        "Same (16,8) geometry here; derived independently for later tuning.",
        TEAL,
    )
    d.card(
        32,
        465,
        893,
        "Thread 17 repeats at rows 2, 18, 34, 50",
        "32 BF16 values per operand. A LDS stride 72; B LDS stride 64.",
        PURPLE,
    )
    d.card(
        32,
        580,
        893,
        "LDS -> K=16 operand registers -> WMMA -> FP32 accumulator",
        "Same buffer transfers and prefetch schedule as stage 07a.",
        BLUE,
    )
    d.text(32, 705, "Block (x,y)=(1,2), K tile 2, thread 17: first staging chunk", 20)
    d.text(32, 748, "A[130,136..143] -> padded LDS; B[130,72..79] -> packed LDS", 20)
    d.save(f"{BASE}/07b-operand-staging/operand-staging")


def parameter_tuning():
    f = Diagram(930, "08 - Tile size and wave arrangement change reuse")
    f.text(
        32,
        66,
        "Cells are 16x16 WMMA output tiles. Labels identify owning WAVE groups.",
        18,
    )
    f.text(
        32,
        110,
        "Reference: 2x2 waves. Selected: 1x4 waves. Both: 128 threads, K stage 32.",
        18,
    )
    f.text(32, 161, "32x32: one atom tile / wave", 19)
    f.text(420, 161, "128x128: 16 atom tiles / wave", 19)
    colors = [BLUE, TEAL, GOLD, PURPLE]
    for row in range(2):
        for col in range(2):
            wave = row + 2 * col
            x, y = 48 + col * 108, 210 + row * 108
            f.box(x, y, 108, 108, colors[wave])
            f.text(x + 37, y + 38, f"W{wave}", 24)
    for row in range(8):
        for col in range(8):
            wave = col % 4
            x, y = 468 + col * 58, 210 + row * 58
            f.box(x, y, 58, 58, colors[wave])
            f.text(x + 13, y + 15, f"W{wave}", 22)
    f.text(32, 469, "8 FP32 accumulators / thread", 19)
    f.text(32, 513, "1024 output blocks for 1024x1024", 18)
    f.text(32, 557, "4608 LDS bytes / block", 18)
    f.text(420, 711, "128 FP32 accumulators / thread; 64 output blocks", 18)
    f.text(420, 748, "18432 LDS bytes / block; repeated operand reuse", 18)
    f.box(32, 802, 893, 83, GOLD)
    f.text(
        48,
        816,
        "Wave 0 owns all tile rows in tile columns 0 and 4; colors identify waves.",
        18,
    )
    f.text(
        48,
        851,
        "Selected natural MMA footprint: 16x64x16. M/N views repeat eight by two.",
        18,
    )
    f.save(f"{BASE}/08-parameter-tuning/register-reuse")

    d = Diagram(550, "08 - Stage 32 K values, consume 16 at a time")
    d.text(32, 70, "Selected block: 128x128x32. Example: stage 0, K=0..31.", 20)
    d.card(32, 130, 430, "LDS: K=0..15", "A: 128x16; B: 16x128", BLUE)
    d.card(496, 130, 430, "LDS: K=16..31", "A: 128x16; B: 16x128", TEAL)
    d.text(32, 244, "rk=0: copy operands, then WMMA", 19)
    d.text(496, 244, "rk=1: reuse operands, then WMMA", 19)
    for x in (247, 711):
        points = [(x, 280), (x, 329), (x - 5, 321), (x, 329), (x + 5, 321)]
        d.draw.line([(px * 2, py * 2) for px, py in points], fill="#14253d", width=4)
        coords = " ".join(f"{px},{py}" for px, py in points)
        d.svg.append(
            f'<polyline points="{coords}" fill="none" stroke="#14253d" stroke-width="2"/>'
        )
    d.card(
        180,
        350,
        600,
        "Same 128x128 FP32 accumulator",
        "128 values / thread stay live across both updates",
        GOLD,
    )
    d.text(
        32, 470, "The prefetched next global tile uses separate staging registers.", 20
    )
    d.text(
        32,
        508,
        "Logical view sizes are shown; register fragments follow native MMA ownership.",
        18,
    )
    d.save(f"{BASE}/08-parameter-tuning/fragment-lifetime")


def lds_buffer_stages():
    d = Figure(405, "11 - Alternate LDS slots while prefetching one tile ahead")
    d.text(32, 67, "Block 0, split 0, group (0,0). Each K tile spans 16 BF16 positions.")
    for i, (step, current, publish) in enumerate(
        (
            ("Prologue", "-", "Tile 0, slot 0"),
            ("Steady step 1", "Tile 0, slot 0", "Tile 1, slot 1"),
            ("Steady step 2", "Tile 1, slot 1", "Tile 2, slot 0"),
            ("Steady step 3", "Tile 2, slot 0", "Tile 3, slot 1"),
        )
    ):
        y = 149 + 47 * i
        d.text(32, y + 9, step, 19)
        d.cell(246, y, current, GOLD if "slot 1" in current else BLUE, 265)
        d.cell(524, y, publish, GOLD if "slot 1" in publish else BLUE, 395)
    d.text(246, 117, "Read for WMMA", 19)
    d.text(524, 117, "Publish from staging registers, then synchronize", 16)
    d.text(32, 355, "Slot 1 starts 768 A elements and 2,048 B elements after slot 0.")
    d.text(32, 382, "After the last publish, the drain reads that slot without a global prefetch.", 17)
    d.save(f"{BASE}/11-lds-buffer-stages/slot-rotation")


def right_register_staging():
    d = Diagram(360, "WMMA lanes 1 and 17 gather a column of B")
    describe(
        d,
        "Both lanes gather column 1 from row-major B. The first K stage reads "
        "offsets 1 through 106 in steps of seven. The second reads 113 and adds zeros.",
    )
    d.text(32, 72, "B has 17 rows and 7 columns. Each cell shows a flat B offset.", 21)
    d.text(32, 129, "Stage 0", 23)
    d.text(32, 226, "Stage 1", 23)
    for i, (value, label) in enumerate(((1, "K=0"), (8, "K=1"), (15, "K=2"), (106, "K=15"))):
        x = 210 + i * 177
        d.cell(x, 104, value, BLUE, 142)
        d.text(x + 4, 170, label, 19)
    for i, (value, label) in enumerate(((113, "K=16"), ("zero", "K=17"), ("zero", "K=18"), ("zero", "K=31"))):
        x = 210 + i * 177
        d.cell(x, 201, value, GOLD if i == 0 else "#e2e8f0", 142)
        d.text(x + 4, 267, label, 19)
    d.text(32, 324, "Registers hold each lane's K values in WMMA input order.", 21)
    d.save(f"{BASE}/16-right-register-staging/b-column-registers")


def main():
    naive()
    naive_views()
    naive_block_windows()
    naive_flat_modes()
    naive_thread_map()
    naive_scalar_steps()
    coalesced()
    column_major_b()
    registers()
    register_thread_windows()
    shared()
    staged_k_windows()
    vectorized_copy()
    matrix()
    mma_native_views()
    tiled_mma_waves()
    lds_swizzle()
    interleaved_loads()
    buffer_access()
    operand_staging()
    parameter_tuning()
    lds_buffer_stages()
    right_register_staging()


if __name__ == "__main__":
    main()
