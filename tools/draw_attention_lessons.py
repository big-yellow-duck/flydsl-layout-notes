"""Draw the worked examples for the attention lessons."""

from draw_divide_comparison import COLORS, Figure

PATH = "01-gpu-programming/16-attention"


def recurrence():
    fig = Figure(359, "One value row of a Gated DeltaNet update")
    fig.text(
        32, 66, "Request 0, value head 0, value row 0. Key channels run left to right."
    )
    rows = (
        ("State read", (2, 4, 0, 0), COLORS[0]),
        ("After decay × 0.5", (1, 2, 0, 0), COLORS[1]),
        ("State written", (2, 2, 0, 0), COLORS[2]),
    )
    for i, (label, values, color) in enumerate(rows):
        y = 111 + i * 60
        fig.text(32, y + 9, label)
        for key, value in enumerate(values):
            fig.cell(260 + key * 62, y, value, color, 62)
    fig.text(540, 111, "Key k = (1, 0, 0, 0)")
    fig.text(540, 155, "Prediction = 1")
    fig.text(540, 199, "Residual = (3 − 1) × 0.5 = 1")
    fig.text(32, 306, "The written row dotted with q = (1, 1, 0, 0) yields output 4.")
    fig.save(f"{PATH}/00-gdn-recurrence/state-row")


def fused_gdn():
    fig = Figure(350, "One block owns a key head and its value heads")
    fig.text(
        32,
        66,
        "Request 1 selects slot 2. Key head 0 supplies Q/K to value heads 0, 1, and 2.",
    )
    labels = ("Q 0", "K 0", "V 0", "V 1", "V 2")
    for i, label in enumerate(labels):
        fig.cell(32 + 114 * i, 109, label, COLORS[0 if i < 2 else 1], 114)
    fig.text(
        32, 184, "For state[2, 0, 0, :], an 8-lane subgroup covers 32 key channels."
    )
    for lane in range(8):
        fig.cell(
            32 + lane * 109, 226, f"{4 * lane}–{4 * lane + 3}", COLORS[lane % 4], 109
        )
        fig.text(42 + lane * 109, 276, f"lane {lane}", 16)
    fig.save(f"{PATH}/01-fused-gdn-decode/state-ownership")


def paged():
    fig = Figure(294, "Translate logical token 8 into a physical K/V read")
    fig.text(
        32, 66, "Request 0 has 9 live tokens. The fixture uses four tokens per page."
    )
    for i, (label, color) in enumerate(
        zip(
            ("8 // 4 = 2", "8 % 4 = 0", "page_table[0, 2]", "physical page, row 0"),
            COLORS,
        )
    ):
        fig.cell(32 + 221 * i, 111, label, color, 217)
    fig.text(32, 187, "Query head 3 belongs to KV head 1. Lane 5 reads channel 5.")
    fig.text(
        32,
        230,
        "The selected key updates the running maximum, sum, and weighted value.",
    )
    fig.save(f"{PATH}/02-paged-gqa-decode/logical-page")


def split_kv():
    fig = Figure(319, "Each split has its own softmax scale")
    fig.text(
        32, 66, "Request 0 uses physical pages 5, 2, and 1. Its logical length is 9."
    )
    for i, (page, tokens) in enumerate(((5, "0–3"), (2, "4–7"), (1, "8"))):
        x = 32 + 297 * i
        fig.cell(x, 111, f"Split {i}    page {page}", COLORS[i], 244)
        fig.text(x + 10, 167, f"Valid tokens {tokens}")
        fig.text(x + 10, 207, "max, sum, numerator")
    fig.text(
        32,
        267,
        "Scale the three partials to one maximum, sum them, then divide and gate.",
    )
    fig.save(f"{PATH}/03-split-kv-decode/merge-partials")


def wmma():
    fig = Figure(322, "One wave computes a tile for three query heads")
    fig.text(
        32,
        65,
        "Tail page of a 19-token request. Keys 16–18 are live in this 16-column tile.",
    )
    for column in range(16):
        fig.cell(
            32 + column * 54, 114, column, COLORS[1] if column < 3 else "#eef1f5", 54
        )
    fig.text(
        32,
        192,
        "Lane 17 uses column 1. Register 0 belongs to query row 1 in the odd half-wave.",
    )
    fig.text(
        32,
        236,
        "Publish that probability in LDS at (row 1, column 1) before the PV matrix multiply.",
    )
    fig.save(f"{PATH}/04-wmma-paged-decode/wave-tile")


def relative_bias():
    fig = Figure(344, "The oldest visible key uses relative distance 16")
    fig.text(
        32, 66, "The query is token 34 and the window is 17. Live keys occupy [18, 35)."
    )
    labels = (
        ("16–17 expired", "#eef1f5"),
        ("18–31 visible", COLORS[0]),
        ("32–34 visible", COLORS[1]),
    )
    for i, (label, color) in enumerate(labels):
        fig.cell(32 + i * 260, 116, label, color, 242)
    fig.text(32, 192, "Key 18 selects projection column 34 − 18 = 16.")
    fig.text(
        32, 236, "Its bias is the dot product of the clipped R vector with that column."
    )
    fig.text(
        32, 280, "The sink contributes one logit and a zero value vector to the merge."
    )
    fig.save(f"{PATH}/05-inkling-relative-bias/relative-window")


if __name__ == "__main__":
    recurrence()
    fused_gdn()
    paged()
    split_kv()
    wmma()
    relative_bias()
