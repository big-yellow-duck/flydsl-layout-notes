"""Generate the selector baseline as a standalone SVG with cell tooltips."""

from pathlib import Path

from report import main

rows = main()
models = list(dict.fromkeys(r["model"] for r in rows))
svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="1350" height="650" viewBox="0 0 1350 650">',
    '<rect width="100%" height="100%" fill="#f5f7fa"/>',
    "<style>text{font-family:system-ui,sans-serif;font-variant-numeric:tabular-nums}g:hover rect{stroke:#031d40;stroke-width:3}</style>",
]


def label(x, y, value, size=15, weight=400, color="#132f46", anchor="start"):
    svg.append(
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" fill="{color}">{value}</text>'
    )


label(36, 42, "RADEON 8060S    /    vLLM    /    NVFP4 W4A16", 15, 700, "#196a6a")
label(36, 88, "Full MoE dispatch as a share of the calibrated roof", 33, 700)
label(
    36,
    121,
    "Each cell shows roof reached (%) and the selected schedule. Hover for median latency, useful throughput and expert counts.",
    17,
)
label(36, 172, "Tokens  M", 16, 650)
for j in range(14):
    label(235 + 80 * j, 172, f"{2**j:,}", 16, 650, anchor="middle")
colors = ["#ffd8ac", "#fbead4", "#e0edf1", "#afdeda", "#66bcb6", "#126968"]
for index, row in enumerate(rows):
    i, j = divmod(index, 14)
    x, y = 196 + 80 * j, 187 + i * 68
    if j == 0:
        label(36, y + 26, row["model"].replace("Inkling", "Inkling 2"), 19, 650)
        label(36, y + 48, f"{row['experts']} experts · top {row['top_k']}", 13)
    pct = row["roof_pct"]
    color = colors[max(0, min(5, int(pct // 10) - 3))]
    fg = "#ffffff" if pct >= 80 else "#132f46"
    tip = (
        f"{row['model']} · M={row['m']} · {row['schedule']} · {row['median_us']:,.1f} µs · "
        f"{row['useful_tflops']:.2f} TFLOP/s · {row['active']} active experts · {row['ideal_limit']} roof"
    )
    svg.append(
        f'<g><title>{tip}</title><rect x="{x}" y="{y}" width="77" height="64" rx="5" fill="{color}"/>'
    )
    label(x + 38, y + 27, f"{pct:.1f}", 18, 700, fg, "middle")
    label(x + 38, y + 48, row["schedule"], 11, 600, fg, "middle")
    svg.append("</g>")
for j, name in enumerate(
    ["Under 40%", "40–50%", "50–60%", "60–70%", "70–80%", "80% and up"]
):
    x = 196 + j * 155
    svg.append(
        f'<rect x="{x}" y="546" width="22" height="16" rx="3" fill="{colors[j]}"/>'
    )
    label(x + 30, 560, name, 14)
label(
    36,
    605,
    "Seeded uniform top-k routes · 21 timed HIP graph replays · Median latency includes palette, routing worklists, projections, activation and reduction.",
    15,
)
label(
    36,
    630,
    "Ideal payload assumes one read per active expert. Reference rates are 244.7 GB/s for reads, 42.08 BF16 TFLOP/s for WMMA and 23.63 for dot.",
    15,
)
Path(__file__).with_name("baseline.svg").write_text("\n".join(svg + ["</svg>"]) + "\n")
