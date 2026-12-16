"""Draw RDNA 4 NVFP4 lesson traces from the recorded experiment tables."""

import csv
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
BASE = Path("01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8")
INK = "#132c46"
BLUE = "#315aa4"
TEAL = "#087568"
ORANGE = "#a54e0b"


def directory(step):
    return next((ROOT / "lessons" / BASE).glob(f"{step:02d}-*"))


def save(fig, step, name="trace"):
    d = ROOT / "assets" / BASE / directory(step).name
    d.mkdir(exist_ok=True, parents=True)
    fig.savefig(d / f"{name}.svg", metadata={"Date": None})
    fig.savefig(d / f"{name}.png", dpi=135)
    plt.close(fig)


def trace(step, title, labels, notes, footer):
    fig, ax = plt.subplots(figsize=(10.4, 2.75))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0, 10.4), ylim=(0, 2.75))
    ax.axis("off")
    ax.text(0.25, 2.26, title, weight="bold", size=15)
    for i, (label, note) in enumerate(zip(labels, notes, strict=True)):
        x = 0.29 + i * 2.51
        c = (BLUE, TEAL, ORANGE, INK)[i]
        ax.add_patch(
            FancyBboxPatch(
                (x, 0.83),
                2.22,
                1.01,
                boxstyle="round,pad=.04,rounding_size=.1",
                edgecolor=c,
                facecolor=c + "0d",
            )
        )
        ax.text(x + 1.11, 1.48, label, ha="center", color=c, weight="bold", size=12)
        ax.text(x + 1.11, 1.04, note, ha="center", size=10)
    ax.text(0.28, 0.29, footer, size=10.5)
    save(fig, step)


def copy_width():
    fig, ax = plt.subplots(figsize=(10.4, 3.55))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0, 10.4), ylim=(0, 3.55))
    ax.axis("off")
    ax.text(
        0.26,
        3.12,
        "One K64 stage   /   64 columns × 2 pairs = 128 copies",
        weight="bold",
        size=15,
    )
    for pair, color in enumerate((BLUE, TEAL)):
        x = 1.72 + 4.25 * pair
        ax.text(
            x + 2,
            2.67,
            f"K{32 * pair}–{32 * pair + 31}    ·    scales {2 * pair} and {2 * pair + 1}",
            ha="center",
            weight="bold",
            color=color,
            size=11,
        )
        for col, y in [(0, 1.99), (1, 1.37), (63, 0.58)]:
            if pair == 0:
                ax.text(0.28, y + 0.16, f"Column {col}", weight="bold")
            ax.add_patch(
                FancyBboxPatch(
                    (x, y),
                    4,
                    0.46,
                    boxstyle="round,pad=.03,rounding_size=.05",
                    edgecolor=color,
                    facecolor=color + "0d",
                )
            )
            start = col * 32 + pair * 16
            ax.text(
                x + 0.21,
                y + 0.16,
                f"Thread {col * 2 + pair}",
                color=color,
                weight="bold",
                size=11,
            )
            ax.text(
                x + 3.8, y + 0.16, f"Bytes {start}–{start + 15}", ha="right", size=11
            )
        ax.text(x + 2, 1.16, "·  ·  ·", ha="center", weight="bold", color=color)
    ax.text(
        0.28,
        0.16,
        "Four waves of 32 threads each. Every thread reads 16 weight bytes and two scale bytes in one round.",
        size=10.5,
    )
    save(fig, 1, "load-width")


def lds_layout():
    """Show each K8 start in units of eight bytes, relative to the slot."""
    fig, ax = plt.subplots(figsize=(11.6, 3.65))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(-4, 16.6), ylim=(-1.35, 4.65))
    ax.axis("off")
    ax.text(
        -3.6,
        3.98,
        "K64   /   One K8 read at column 16 across sixteen FP8 rows",
        weight="bold",
        size=15,
    )
    ax.text(-3.6, 3.27, "Logical row", color=INK, weight="bold")
    for r in range(16):
        ax.text(r + 0.5, 3.27, str(r), ha="center", weight="bold", color=INK)
    for y, label, pitch, color in (
        (2, "Plain   ·   64 B", 64, ORANGE),
        (1, "Padded   ·   72 B", 72, BLUE),
        (0, "XOR   ·   64 B", 64, TEAL),
    ):
        ax.text(-3.6, y + 0.45, label, color=color, va="center", weight="bold")
        for r in range(16):
            pos = pitch * r + 16
            if y == 0:
                pos ^= ((pos >> 7) & 7) << 3
            pair = pos % 128 // 8
            highlight = y == 0 and r == 6
            ax.add_patch(
                FancyBboxPatch(
                    (r + 0.08, y + 0.08),
                    0.84,
                    0.74,
                    boxstyle="round,pad=0.02,rounding_size=0.09",
                    facecolor=color if highlight else color + "16",
                    edgecolor="none",
                )
            )
            ax.text(
                r + 0.5,
                y + 0.45,
                str(pair),
                va="center",
                ha="center",
                color="white" if highlight else color,
                weight="bold",
            )
    ax.text(
        -3.6,
        -0.54,
        "Cells show (byte offset mod 128) ÷ 8.   Row 6 with XOR starts at byte 392, so its K8 starts in position 1.",
        size=11,
    )
    save(fig, 8)


def main():
    plt.rcParams.update(
        {"svg.hashsalt": "nvfp4-k16", "text.color": INK, "font.size": 10}
    )
    with (directory(3) / "results/compute.csv").open() as f:
        rows = list(csv.DictReader(f))
    trace(
        3,
        "K16 arithmetic   /   R9700 register loop",
        ["WMMA", "Add LUT", "Add scaling", "Both costs"],
        [r["tflops"] + " TFLOP/s" for r in rows],
        "Each wave computes 64 × 16 outputs. Only the last two loops multiply each K16 partial by a scale.",
    )
    trace(
        4,
        "One lane   /   Four column fragments",
        ["Column 0", "Column 1", "Column 2", "Column 3"],
        ["Slots 0–31", "Slots 32–63", "Slots 64–95", "Slots 96–127"],
        "Column 2 starts at slot 64. Its sixth partial updates slot 69. Reuse the 32 temporary slots for the next column.",
    )
    trace(
        5,
        "Two LDS slots   /   Five K32 stages",
        ["Stage 0", "Stage 1", "Stage 2", "Stages 3, 4"],
        [
            "Slot 0  ·  K0–31",
            "Slot 1  ·  K32–63",
            "Slot 0  ·  K64–95",
            "Slots 1, 0  ·  K96–159",
        ],
        "Read the current slot while the next tile waits in registers. A, decoded B and block scales rotate together.",
    )
    with (ROOT / "experiments/nvfp4-rdna4/results/columns.csv").open() as f:
        rows = list(csv.DictReader(f))
    values = [
        statistics.median(
            float(r["prepared"])
            for r in rows
            if r["n"] == "5120" and r["m"] == "512" and r["variant"] == name
        )
        for name in ("previous", "k32_1", "k32_2", "k64_1")
    ]
    trace(
        6,
        "Down projection   /   M = 512, prepared panels",
        ["Previous tile", "K32  ·  1 slot", "K32  ·  2 slots", "K64  ·  1 slot"],
        [f"{x:.3f} µs" for x in values],
        "The last three use a 128 × 128 tile. The K64 schedule loads each pair of K16 groups together.",
    )
    trace(
        7,
        "One packed word   /   K0 through K7",
        ["Checkpoint", "Low codes", "High codes", "Panel bytes"],
        [
            "10   32   54   76",
            "00   01   02   03",
            "40   50   60   70",
            "40   51   62   73",
        ],
        "Hex bytes in increasing address order. Byte 0 pairs K0 and K4. Byte 3 pairs K3 and K7.",
    )
    copy_width()
    lds_layout()


if __name__ == "__main__":
    main()
