"""A two-panel view of latency savings and the calibrated roof at each M."""

import csv
from html import escape

from outcomes import RESULTS

with (RESULTS / "primary.csv").open() as f:
    cases = list(csv.DictReader(f))
models = list(dict.fromkeys(c["model"] for c in cases))
assert len(models) == 5
grid = {(c["model"], int(c["m"])): c for c in cases}
assert len(grid) == 70
ink = "#142e40"
slate = "#4d6676"
muted = "#e9edf0"
teal = "#086759"
s = [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1350 835" width="1350" height="835" role="img" aria-labelledby="title desc">',
    '<title id="title">Radeon 8060S NVFP4 expert dispatch by token count</title>',
    '<desc id="desc">Full layer latency change and calibrated roof fraction for five model shapes at each power of two. Each cell has a tooltip with both timings.</desc>',
    "<style>text{font-family:system-ui,sans-serif;font-variant-numeric:tabular-nums}g:hover rect{stroke:#101f30;stroke-width:2.5}</style>",
    '<rect width="100%" height="100%" fill="#fafbfc"/>',
]


def text(x, y, value, size=15, weight=400, color=ink, anchor="start"):
    s.append(
        f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{escape(str(value))}</text>'
    )


text(35, 38, "vLLM  /  FlyDSL  /  Radeon 8060S", 15, 700, teal)
text(35, 81, "NVFP4 MoE selector performance", 34, 720)
text(
    35,
    112,
    "Full expert layer with resident weights and routes. Each column doubles the number of tokens.",
    17,
    400,
    slate,
)
for panel, y0 in enumerate((160, 484)):
    if not panel:
        text(35, y0, "Latency saved", 22, 700)
        text(
            235,
            y0,
            "Higher is faster. A dash means both selectors chose the same configuration.",
            16,
            400,
            slate,
        )
    else:
        text(35, y0, "Roof reached", 22, 700)
        text(
            235,
            y0,
            "Useful work as a share of the calibrated roof for the tuned configuration.",
            16,
            400,
            slate,
        )
    text(35, y0 + 33, "Tokens", 14, 650, slate)
    for j in range(14):
        text(186 + 80 * j + 38, y0 + 33, 2**j, 14, 620, slate, "middle")
    for i, model in enumerate(models):
        y = y0 + 46 + i * 46
        text(35, y + 26, model.replace("Inkling", "Inkling 2"), 17, 650)
        for j in range(14):
            c = grid[model, 2**j]
            before = float(c["before_us"])
            after = float(c["after_us"])
            p = float(c["saving_pct"])
            q = float(c["after_roof_pct"])
            same = c["changed"] == "False"
            if panel:
                colors = [
                    "#ebf1f8",
                    "#d3e8f2",
                    "#a2d3e7",
                    "#5facca",
                    "#266e94",
                    "#134667",
                ]
                level = min(5, max(0, int(q // 10) - 3))
                bg = colors[level]
                fg = ink if level <= 3 else "white"
                label = f"{q:.1f}%"
            elif same:
                bg = muted
                fg = slate
                label = "–"
            else:
                level = sum(p >= mark for mark in (0, 2, 5, 10, 15))
                bg = ["#f6d5c1", "#e0f2f0", "#bfe5db", "#84caba", "#237e71", "#07564c"][
                    level
                ]
                fg = ink if level <= 3 else "white"
                label = f"{p:.1f}%"
            x = 186 + 80 * j
            tip = (
                f"{model} · M={2**j} · {c['before']} → {c['after']} · "
                f"{before:,.1f} → {after:,.1f} µs · {c['pair_wins']}/{c['pairs']} paired wins · "
                f"{float(c['before_roof_pct']):.1f}% → {q:.1f}% of roof"
            )
            s.append(
                f'<g><title>{escape(tip)}</title><rect x="{x}" y="{y}" width="76" height="41" rx="4" fill="{bg}"/>'
            )
            text(x + 38, y + 26, label, 16, 660, fg, "middle")
            s.append("</g>")
text(
    35,
    793,
    f"Seeded uniform routing · BF16 activations · {cases[0]['pairs']} timing pairs per cell · Median HIP graph time including both projections, activation, routing worklists and reduction.",
    15,
    400,
    slate,
)
text(
    35,
    818,
    "The roof assumes one weight read per active expert. Calibration uses 244.7 GB/s, 42.08 TFLOP/s for WMMA and 23.63 TFLOP/s for dot products.",
    15,
    400,
    slate,
)
(RESULTS / "comparison.svg").write_text("\n".join(s + ["</svg>"]) + "\n")
