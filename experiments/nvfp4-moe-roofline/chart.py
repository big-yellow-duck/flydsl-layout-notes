"""Draw the Qwen4 reference roof and the shape-selected layer measurements."""

from math import log2


def chart(rows, limits):
    bw, dense, dot = limits
    rows = [r for r in rows if r["model"] == "Qwen4"]
    ink, muted, grid = "#142c3b", "#476073", "#dbe3ea"
    output = [
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1190 608" width="1190" height="608" font-family="DejaVu Sans, sans-serif" role="img">
<title>Qwen4 routed MoE roofline on Radeon 8060S</title>
<desc>Useful throughput against minimum-payload intensity. The deepest relative gap occurs at 1224 tokens. Each measurement covers one full routed layer.</desc>
<rect width="1190" height="608" fill="#fafcfe"/>"""
    ]

    def text(x, y, s, size=14, fill=ink, anchor="start", weight=400):
        output.append(
            f'<text x="{x:.1f}" y="{y:.1f}" fill="{fill}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>'
        )

    def line(x, y, a, b, color=grid, width=1, dash="none"):
        output.append(
            f'<path d="M{x:.2f} {y:.2f} L{a:.2f} {b:.2f}" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>'
        )

    def X(ai):
        return 80 + 74 * (log2(ai) - 1)

    def Y(rate):
        return 508 - 50 * (log2(rate) + 2)

    text(37, 40, "Qwen4  ·  NVFP4 routed MoE", 25, weight=700)
    text(
        37,
        68,
        "Radeon 8060S   /   Lesson 11   /   Recorded top-8 routes   /   Full layer, median of 21 graph samples",
        15,
        muted,
    )
    text(38, 98, "Useful TFLOP/s", 14, weight=700)
    for i in range(1, 11):
        x = X(2**i)
        line(x, 108, x, 508)
        text(x, 531, str(2**i), 13, muted, "middle")
    for j in range(-2, 7):
        y = Y(2**j)
        line(80, y, 746, y)
        text(67, y + 5, f"{2**j:g}", 13, muted, "end")
    text(
        413,
        560,
        "Useful FLOP per byte of minimum input and output traffic",
        14,
        ink,
        "middle",
    )
    ridge = dense * 1000 / bw
    line(80, Y(2 * bw / 1000), X(ridge), Y(dense), ink, 3)
    line(X(ridge), Y(dense), 746, Y(dense), ink, 3)
    text(741, Y(dense) - 8, f"BF16 matrix   {dense:.1f}", 14, ink, "end", 700)
    line(X(dot * 1000 / bw), Y(dot), 595, Y(dot), muted, 2, "5 4")
    text(600, Y(dot) + 5, f"Dot  {dot:.1f}", 13, muted)
    text(131, 209, f"{bw:.1f} GB/s", 16, ink, weight=700)
    line(220, 214, X(16), Y(16 * bw / 1000) - 6, muted)
    text(792, 109, "Tokens", 13, muted)
    text(872, 109, "Schedule", 13, muted)
    text(1146, 109, "Roof reached", 13, muted, "end")
    offsets = [
        (-14, 15),
        (0, 26),
        (20, 19),
        (9, 23),
        (5, 24),
        (5, 24),
        (9, 25),
        (0, 26),
    ]
    for j, r in enumerate(rows):
        color = "#126592" if j < 4 else "#bc4b1b" if j < 7 else "#057668"
        t = f"{r['t']:,}"
        x, y = X(r["ai"]), Y(r["tflops"])
        dx, dy = offsets[j]
        output.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6.7" stroke="white" stroke-width="2" fill="{color}"><title>{t} tokens, {r["tflops"]:.2f} TFLOP/s, {r["us"]:.1f} µs</title></circle>'
        )
        text(x + dx, y + dy, t, 14, color, "middle", 700)
        cy = 144 + 47 * j
        text(846, cy, t, 15, ink, "end", 700)
        text(872, cy, r["schedule"], 13, ink)
        line(972, cy - 5, 1071, cy - 5, grid, 9)
        line(972, cy - 5, 972 + r["roof_pct"] * 0.99, cy - 5, color, 9)
        text(1146, cy, f"{r['roof_pct']:.1f}%", 14, ink, "end")
    text(
        37,
        593,
        "Each active expert is counted once. Reference lines use measured streaming reads, BF16 dot and dense matrix throughput.",
        14,
        muted,
    )
    return "\n".join(output + ["</svg>", ""])
