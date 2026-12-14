"""Plot the R9700 large-M timing ratios from the matched pipeline benchmark."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
LESSON = Path("01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/01-fused-matmul")


def main():
    with (ROOT / "lessons" / LESSON / "results/large/comparison.csv").open() as f:
        data = list(csv.DictReader(f))
    plt.rcParams.update(
        {
            "svg.hashsalt": "nvfp4-large",
            "font.size": 10,
            "text.color": "#1c334f",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.71, bottom=0.16, wspace=0.09)
    fig.text(
        0.07,
        0.9,
        "R9700   /   Large batches with FP8 activations",
        weight="bold",
        size=16,
    )
    fig.text(
        0.07,
        0.82,
        "BF16 pipeline time ÷ fused WMMA time     •     Above 1× favors WMMA. Below 1× favors BF16.",
        size=11,
    )
    for ax, n, title in zip(
        axes, (5120, 17408), ("Down projection", "Gate projection"), strict=True
    ):
        rows = [r for r in data if int(r["n"]) == n]
        ax.set_title(title, loc="left", weight="bold")
        ax.axhline(1, color="#182d44", ls="--", lw=1.25)
        for prefix, label, color, marker in (
            ("", "Prepared panels", "#006d69", "o"),
            ("raw_", "Raw checkpoint", "#b45017", "s"),
        ):
            ratio = [
                float(r[prefix + "bf16"]) / float(r[prefix + "wmma"]) for r in rows
            ]
            ax.plot(
                range(len(rows)), ratio, marker=marker, color=color, lw=2, label=label
            )
        ax.set_xticks(range(len(rows)), [row["m"] for row in rows])
        ax.set_xlabel("Activation rows (M)", labelpad=9)
        ax.grid(axis="y", color="#d7dfe5", lw=0.6)
        ax.yaxis.set_major_formatter("{x:.2f}×")
    axes[1].legend(ncol=2, loc="lower right", bbox_to_anchor=(1, 1), frameon=False)
    path = ROOT / "assets" / LESSON / "large"
    fig.savefig(path.with_suffix(".svg"), metadata={"Date": None})
    fig.savefig(path.with_suffix(".png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
