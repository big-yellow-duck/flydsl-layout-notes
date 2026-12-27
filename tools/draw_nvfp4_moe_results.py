"""Plot the measured graph replays from the NVFP4 routed-expert experiment."""

import gzip
import json
import math
from html import escape
from pathlib import Path

from draw_lesson_visuals import Diagram

DATA = Path(__file__).resolve().parents[1] / "experiments/nvfp4-moe-rdna3/results"
ASSETS = "01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/results"
GREEN = "#007962"
VIOLET = "#6d48bb"
ORANGE = "#af490d"
GRID = "#cdd8e6"


def point(d, x, y, color, label, shape="dot", r=3.8):
    rect = (2 * (x - r), 2 * (y - r), 2 * (x + r), 2 * (y + r))
    if shape == "dot":
        d.draw.ellipse(rect, fill=color)
        mark = f'circle cx="{x:.2f}" cy="{y:.2f}" r="{r}"'
    elif shape == "square":
        d.draw.rectangle(rect, fill=color)
        mark = f'rect x="{x - r:.2f}" y="{y - r:.2f}" width="{2 * r}" height="{2 * r}"'
    else:
        side = round(r * 1.3, 1)
        coords = [(x, y - side), (x + side, y + r), (x - side, y + r)]
        d.draw.polygon([(2 * a, 2 * b) for a, b in coords], fill=color)
        points = " ".join(f"{a:.2f},{b:.2f}" for a, b in coords)
        mark = f'polygon points="{points}"'
    tag = mark.split()[0]
    d.svg.append(f'<{mark} fill="{color}"><title>{escape(label)}</title></{tag}>')


def grid(d, x0, y0, x1, y1):
    d.draw.line((2 * x0, 2 * y0, 2 * x1, 2 * y1), fill=GRID, width=2)
    d.svg.append(f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y1}" stroke="{GRID}"/>')


def plot(trials, control, latency):
    if latency:
        title = "Routed layer time across the recorded token counts"
        subtitle = "Graph time in milliseconds. Each point is the median for one recording. Both axes use log scales."
        series = [
            ("bf16", "Dense BF16 vLLM", VIOLET, "triangle"),
            ("triton", "Packed vLLM", ORANGE, "square"),
            ("selected", "Packed FlyDSL", GREEN, "dot"),
        ]
        ticks = [0.1, 0.3, 1, 3, 10, 30, 100]

        def ypos(v):
            return 476 - 330 * math.log(v / 0.05, 2000)
    else:
        title = "Which resource is closest to its measured reference?"
        subtitle = "Useful work per second divided by an independent measurement on the same GPU."
        series = [
            ("reads", f"Weight bytes  /  {control['GBs']:.1f} GB/s", GREEN, "dot"),
            (
                "math",
                f"GEMM work  /  {control['TFLOPs']:.1f} TFLOP/s",
                VIOLET,
                "triangle",
            ),
        ]
        ticks = [0, 20, 40, 60, 80, 100]

        def ypos(v):
            return 476 - 330 * v / 100

    d = Diagram(602, title)
    d.text(32, 65, subtitle, 17)
    for j, (_, label, color, style) in enumerate(series):
        x = 96 + j * (263 if latency else 385)
        point(d, x, 115, color, label, style)
        d.text(x + 13, 104, label, 17)

    def xpos(t):
        return 96 + 790 * math.log2(t) / 13

    for v in ticks:
        y = ypos(v)
        grid(d, 88, y, 897, y)
        d.text(34, y - 9, str(v) + ("" if latency else "%"), 16)
    for t in (1, 4, 16, 64, 256, 1024, 4096, 8192):
        x = xpos(t)
        grid(d, x, 146, x, 476)
        d.text(x - 5 * len(str(t)), 488, t, 16)
    for key, _, color, shape in series:
        for name, c in trials:
            t = c["tokens"]
            times = c["median_us"]
            if latency:
                val = times[key] / 1000
            elif key == "reads":
                val = (
                    100 * c["weight_bytes"] / (1e3 * times["selected"] * control["GBs"])
                )
            else:
                val = (
                    100
                    * 6
                    * t
                    * 8
                    * 2048
                    * 512
                    / (1e6 * times["selected"] * control["TFLOPs"])
                )
            point(
                d,
                xpos(t),
                ypos(val),
                color,
                f"{name} · {t} tokens · {key} {val:.3f}",
                shape,
            )
    d.text(338, 523, "Tokens per routed layer call", 19)
    footer = (
        "Default vLLM tiles. BF16 uses pre-expanded weights. All three paths receive the same routes."
        if latency
        else "One copy of each active expert counts toward useful bytes. Padding and repeated reads are excluded."
    )
    d.text(32, 566, footer, 16)
    d.save(ASSETS + ("/latency" if latency else "/throughput"))


def plot_choices(data):
    cases = data["cases"]
    mixed, medium, selected = data["args"]["variants"]
    series = (
        (medium, "32-row WMMA", VIOLET, "triangle"),
        (mixed, "Counted experts", ORANGE, "square"),
        (selected, "Four-row gate", GREEN, "dot"),
    )
    d = Diagram(602, "How much does routing change the time for 64 tokens?")
    d.text(
        32,
        65,
        "Graph time in milliseconds on 372 recordings. Each call has 512 routes.",
        17,
    )
    for j, (_, label, color, style) in enumerate(series):
        x = 96 + j * 263
        point(d, x, 115, color, label, style)
        d.text(x + 13, 104, label, 17)

    def xpos(count):
        return 96 + 790 * count / 220

    upper = (
        math.ceil(max(max(c["median_us"].values()) for c in cases.values()) / 500) * 0.5
    )

    def ypos(ms):
        return 476 - 330 * ms / upper

    for half in range(int(2 * upper) + 1):
        y = ypos(half / 2)
        grid(d, 88, y, 897, y)
        d.text(39, y - 9, f"{half / 2:.1f}", 16)
    for n in range(0, 221, 20):
        x = xpos(n)
        grid(d, x, 146, x, 476)
        d.text(x - 5 * len(str(n)), 488, n, 16)
    for key, label, color, style in series:
        for name, case in cases.items():
            active = case["active"]
            ms = case["median_us"][key] / 1000
            tooltip = f"{name} · {active} experts · {label} {ms:.3f} ms"
            point(d, xpos(active), ypos(ms), color, tooltip, style, r=2.6)
    d.text(331, 523, "Experts with at least one route", 19)
    d.text(
        32,
        566,
        "All three schedules use the same NVFP4 weights. Each schedule reuses a single graph.",
        16,
    )
    d.save(ASSETS + "/choices")


def main():
    control = json.loads((DATA / "controls.json").read_text())
    trials = []
    for suite in ("queue1", "small", "int4"):
        data = json.loads(gzip.decompress((DATA / f"{suite}.json.gz").read_bytes()))
        trials.extend(data["cases"].items())
    plot(trials, control, True)
    plot(trials, control, False)
    plot_choices(json.loads(gzip.decompress((DATA / "choices.json.gz").read_bytes())))


if __name__ == "__main__":
    main()
