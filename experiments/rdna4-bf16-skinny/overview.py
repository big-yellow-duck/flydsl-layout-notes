"""Render the per-M route mix and latency savings from the measured CSV."""

import csv
from pathlib import Path

INK = "#173844"
MUTED = "#53717c"
TEAL = "#08786b"
BLUE = "#3667ac"
ROUTES = [
    ("wmma", "Original WMMA", "#96b8de"),
    ("dot", "Wave dot", TEAL),
    ("local_k", "Local split-K", "#eaac43"),
    ("prefetch", "WMMA prefetch", BLUE),
    ("vllm", "vLLM fallback", "#dae4eb"),
]


def draw(records, overall):
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 792" width="1100" height="792" role="img" aria-labelledby="t d">',
        '<title id="t">BF16 projection performance on two R9700 GPUs</title>',
        '<desc id="d">Default route counts and latency saved against vLLM across 109 weight shapes for every M value. See dispatch_summary.csv for the data.</desc>',
        '<rect width="1100" height="792" fill="#fff"/>',
        '<g font-family="DejaVu Sans, sans-serif" font-size="14" fill="#173844">',
    ]

    def text(x, y, value, size=14, color=INK, weight=400, anchor="start"):
        parts.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" font-size="{size}" font-weight="{weight}">{value}</text>'
        )

    def rect(x, y, w, h, color):
        parts.append(
            f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" rx="1" fill="{color}"/>'
        )

    text(34, 36, "RADEON AI PRO R9700    /    GFX1201    /    BF16", 14, TEAL, 700)
    text(34, 76, "Which kernel wins each projection?", 30, INK, 700)
    text(
        34,
        105,
        "109 weights at each M   ·   24 interleaved rounds per GPU   ·   Savings include every fallback at 0%",
        16,
        MUTED,
    )
    rect(34, 126, 1032, 1, "#dce6e7")
    text(76, 158, "Default dispatch", 18, INK, 700)
    text(598, 158, "Latency saved vs vLLM", 18, INK, 700)
    for x, (key, title, color) in zip([36, 200, 322, 463, 648], ROUTES, strict=True):
        rect(x, 177, 12, 12, color)
        text(x + 19, 188, title, 14, MUTED)
    text(54, 224, "M", 14, MUTED, 700, "end")
    text(76, 224, "Weight shapes by route", 14, MUTED, 700)
    text(540, 224, "FlyDSL", 14, MUTED, 700, "end")
    for x, heading in [(592, "After eviction"), (756, "Repeated"), (918, "Reuse on")]:
        text(x, 224, heading, 14, MUTED, 700)
    peak = max(
        float(r[f"{k}_saved_pct"]) for r in records for k in ["first", "hot", "repeat"]
    )
    scale = 82 / max(1, peak)
    for i, r in enumerate(records + [overall]):
        y = 249 + i * 27
        if i % 2 == 0:
            rect(22, y - 17, 1056, 26, "#f3f7f8")
        bold = 700 if r["m"] == "all" else 400
        count = int(r["cases"])
        text(54, y + 1, r["m"].title(), 14, INK, bold, "end")
        left = 76
        for kernel, _, color in ROUTES:
            width = int(r["default_" + kernel]) * 389 / count
            if width:
                rect(left, y - 12, width, 15, color)
            left += width
        text(540, y + 1, f"{count - int(r['default_vllm']):,}", 14, INK, bold, "end")
        for key, x, color in [
            ("first", 592, TEAL),
            ("hot", 756, TEAL),
            ("repeat", 918, BLUE),
        ]:
            value = float(r[key + "_saved_pct"])
            rect(x, y - 10, max(0, value * scale), 11, color)
            text(x + 144, y + 1, f"{value:.1f}%", 14, INK, bold, "end")
    rect(34, 729, 1032, 1, "#dce6e7")
    text(
        34,
        752,
        "After eviction and Repeated use the same default route. Reuse on permits a separate route for back-to-back weights.",
        14,
        MUTED,
    )
    text(
        34,
        775,
        "Each percentage uses the geometric mean of per-case latency ratios. The All row covers 1,853 cases.",
        14,
        MUTED,
    )
    parts.extend(["</g>", "</svg>"])
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    with open("dispatch_summary.csv") as f:
        rows = list(csv.DictReader(f))
    Path("dispatch.svg").write_text(
        draw([r for r in rows if r["m"].isdigit()], rows[-1])
    )
