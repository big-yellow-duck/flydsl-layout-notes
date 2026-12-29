"""Draw the two gfx1201 BF16 projection traces with Pillow."""

from draw_lesson_visuals import BLUE, GOLD, GRAY, PURPLE, TEAL, Diagram

ROOT = "01-gpu-programming/13-matmul"


def native():
    fig = Diagram(438, "Native weight rows   /   follow block 1, thread 35")
    fig.text(
        32,
        68,
        "W has 64 rows of 512 BF16 values. Each block owns 32 rows of W and 32 columns of C.",
    )
    fig.box(32, 112, 436, 42, GRAY)
    fig.box(468, 112, 456, 42, BLUE)
    fig.text(47, 122, "Block 0     W rows 0–31")
    fig.text(485, 122, "Block 1     W rows 32–63     •     local row 3 = 35")
    fig.text(
        32,
        180,
        "Row 35     /     thread 35 loads eight consecutive K values per stage on this row.",
    )
    for i, (start, x) in enumerate([(24, 32), (280, 492)]):
        fig.text(
            x,
            222,
            f"Stage {i}      K = {start}–{start + 7}      offset {35 * 512 + start}",
            17,
        )
        for j in range(8):
            fig.cell(
                x + 53 * j, 253, 4 if j % 2 == 0 else "−1", GOLD if j < 2 else BLUE, 53
            )
    fig.text(
        32,
        325,
        "Both stages reuse the same LDS tile. Its row pitch is 256 + 8 = 264 BF16 elements.",
    )
    fig.box(32, 365, 892, 46, TEAL)
    fig.text(
        48,
        378,
        "First LDS offset = 3 × 264 + 24 = 816     •     The second stage replaces the first after a barrier.",
    )
    fig.save(f"{ROOT}/17-native-transposed-b/row")


def reduction():
    fig = Diagram(503, "One wave, one column   /   follow C[0, 35]")
    fig.text(
        32,
        68,
        "Each lane owns eight K values in stage 0 and eight more in stage 1. The numbers are FP32 sums.",
    )
    for x, label in [
        (42, "Lane"),
        (162, "Stage 0"),
        (456, "Stage 1"),
        (748, "Partial sum"),
    ]:
        fig.text(x, 115, label, 18)
    for i, (lane, p, q, r) in enumerate(
        [
            ("0", "K 0–7       gives   12", "K 256–263     gives   0", "12"),
            ("3", "K 24–31   gives     5", "K 280–287     gives  −8", "−3"),
            ("Other 30", "Each contributes 0", "Each contributes 0", "0"),
        ]
    ):
        y = 145 + 51 * i
        color = (BLUE, GOLD, GRAY)[i]
        for x, w, v in [(32, 120, lane), (152, 294, p), (446, 292, q), (738, 186, r)]:
            fig.cell(x, y, v, color, w)
    fig.text(
        32,
        320,
        "XOR partners     /     each step doubles the number of lanes represented in a sum.",
    )
    for i, (mask, total) in enumerate(
        [(1, "12"), (2, "9"), (4, "9"), (8, "9"), (16, "9")]
    ):
        x = 32 + i * 181
        fig.text(x, 362, f"Mask {mask}", 16)
        fig.cell(x, 389, f"Lane 0    {total}", TEAL if i else BLUE, 169)
        if i < 4:
            fig.arrow(x + 162, 410, x + 180, 410)
    fig.text(
        32,
        456,
        "Mask 2 brings the sum from lanes 2 and 3 to lane 0. Lane 0 writes 9 to column 35.",
    )
    fig.save(f"{ROOT}/18-wave-dot/reduction")


if __name__ == "__main__":
    native()
    reduction()
