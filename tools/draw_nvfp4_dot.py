"""Draw the two-lane K32 trace and the R9700 small-M comparison."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
LESSON = Path(
    "01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/02-packed-dot-gemv"
)
BLUE = "#2553ac"
TEAL = "#007969"
INK = "#152a43"


def save(fig, name):
    folder = ROOT / "assets" / LESSON
    folder.mkdir(parents=True, exist_ok=True)
    for fmt in ("svg", "png"):
        fig.savefig(
            folder / f"{name}.{fmt}",
            dpi=150,
            metadata={"Date": None} if fmt == "svg" else {},
        )
    plt.close(fig)


def trace():
    fig, ax = plt.subplots(figsize=(11, 3.5))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 11), ylim=(0, 3.5))
    ax.axis("off")
    ax.text(
        0.28,
        3.06,
        "One output at (0, 0)   /   Four FP8 dots per lane",
        size=16,
        weight="bold",
    )
    for x, label in zip(
        (0.9, 2.55, 4.66, 6.65, 9.24),
        ("K range", "Panel bytes", "Dot4 sums", "Scale group", "XOR 1 and store"),
        strict=True,
    ):
        ax.text(x, 2.52, label, ha="center", weight="bold")
    for i, color in enumerate((TEAL, BLUE)):
        y = 1.89 - i * 0.85
        for x, label in zip(
            (0.9, 2.55, 4.66, 6.65),
            (
                f"Lane {i}\n{i * 16}–{i * 16 + 15}",
                f"W[{i * 8}–{i * 8 + 7}]\nS[{i}]",
                "4 + 4 + 4 + 4",
                ("16 × 1 = 16", "16 × 1.5 = 24")[i],
            ),
            strict=True,
        ):
            ax.text(
                x,
                y,
                label,
                ha="center",
                va="center",
                color=color,
                weight="bold",
                bbox={
                    "boxstyle": "round,pad=.44",
                    "fc": color + "10",
                    "ec": color + "66",
                },
            )
        ax.annotate(
            "",
            (8.12, 1.48),
            (7.49, y),
            arrowprops={"arrowstyle": "->", "color": color, "lw": 1.7},
        )
    ax.text(
        9.34,
        1.48,
        "Lane 0\n(16 + 24) × 0.5\nBF16  20",
        ha="center",
        va="center",
        size=13,
        weight="bold",
        color="white",
        bbox={"boxstyle": "round,pad=.62", "fc": INK, "ec": INK},
    )
    ax.text(
        0.28,
        0.24,
        "Each weight byte is 0x22. Every FP8 activation and decoded weight is 1. The output writer applies the tensor scale once.",
        size=10,
    )
    save(fig, "lanes")


def chart(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4), sharey=True)
    fig.subplots_adjust(top=0.75, bottom=0.17, left=0.075, right=0.97, wspace=0.13)
    fig.text(
        0.07,
        0.89,
        "R9700   /   Prepared weights    ·    Percent of modeled roof",
        weight="bold",
        size=15,
    )
    for ax, name in zip(axes, ("down", "gate"), strict=True):
        group = [r for r in rows if r["projection"] == name]
        ax.axhline(100, color=INK, lw=1, ls="--")
        for kind, color, marker in [("dot", TEAL, "o"), ("wmma", BLUE, "s")]:
            ax.plot(
                range(len(group)),
                [float(r[kind + "_pct"]) for r in group],
                marker=marker,
                color=color,
                label="FP8 dot4" if kind == "dot" else "FP8 WMMA",
                lw=2,
                ms=7,
                markerfacecolor="white" if kind == "wmma" else color,
            )
        ax.set_xticks(range(len(group)), [r["m"] for r in group])
        ax.set(
            xlabel="Activation rows (M)",
            ylim=(
                min(float(r[k + "_pct"]) for r in rows for k in ("wmma", "dot")) - 3,
                102,
            ),
        )
        ax.set_title(name.title() + " projection", loc="left", weight="bold")
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["right", "top"]].set_visible(False)
    axes[1].legend(ncol=2, loc="lower right", bbox_to_anchor=(1, 1.0), frameon=False)
    save(fig, "comparison")


if __name__ == "__main__":
    plt.rcParams.update({"svg.hashsalt": "dot", "text.color": INK, "font.size": 11})
    trace()
    path = ROOT / "lessons" / LESSON / "results/comparison.csv"
    if path.exists():
        chart(path)
