"""Draw the R9700 W4A8 roofline from the measured schedules with Matplotlib."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

ROOT = Path(__file__).resolve().parents[1]
LESSON = Path("01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/01-fused-matmul")


def main():
    with (ROOT / "lessons" / LESSON / "results/roofline.csv").open() as stream:
        data = list(csv.DictReader(stream))
    plt.rcParams.update(
        {
            "svg.hashsalt": "nvfp4",
            "font.size": 10,
            "text.color": "#14253d",
            "axes.labelcolor": "#14253d",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.9), sharey=True)
    for ax, projection in zip(axes, ("down", "gate"), strict=True):
        ax.set_title(f"{projection.title()} projection", loc="left", weight="bold")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(2, 2400)
        ax.set_ylim(0.42, 650)
        ax.grid(which="major", color="#dfe7f1", lw=0.7)
        ax.plot(
            [2, 383 / 0.64, 2400],
            [1.28, 383, 383],
            color="#50617a",
            lw=1.8,
            label="Ideal roof",
        )
        ax.text(1900, 425, "383 TFLOP/s", ha="right", fontsize=9)
        ax.text(12, 14, "640 GB/s", rotation=39, fontsize=9)
        for layout, marker, label, color in (
            ("baseline_tflops", "o", "First eligible schedule", "#1266b0"),
            ("tflops", "^", "Selected schedule", "#b3480e"),
        ):
            rows = [r for r in data if r["projection"] == projection]
            x = [float(r["intensity"]) for r in rows]
            y = [float(r[layout]) for r in rows]
            ax.scatter(
                x,
                y,
                marker=marker,
                s=55,
                c=color,
                label=label,
                zorder=4,
                edgecolors="white",
                linewidths=0.6,
            )
            if layout == "baseline_tflops":
                for row, xi, yi in zip(rows, x, y, strict=True):
                    ax.annotate(
                        "M=" + row["m"],
                        (xi, yi),
                        xytext=(0, -18),
                        textcoords="offset points",
                        ha="center",
                        fontsize=9,
                    )
        ax.set_xticks([4, 16, 64, 256, 1024])
        ax.set_yticks([1, 4, 16, 64, 256])
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(ScalarFormatter())
        ax.set_xlabel("Useful FLOPs per compulsory byte")
    axes[0].set_ylabel("Useful TFLOP/s")
    fig.suptitle(
        "R9700    /    NVFP4 × FP8 → BF16    /    prepared weights",
        weight="bold",
        fontsize=15,
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.99))
    target = ROOT / "assets" / LESSON / "roofline"
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target.with_suffix(".svg"), metadata={"Date": None})
    fig.savefig(target.with_suffix(".png"), dpi=160)


if __name__ == "__main__":
    main()
