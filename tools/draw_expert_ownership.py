"""Regenerate the expert ownership walkthroughs with Pillow."""

from draw_lesson_visuals import BLUE, GOLD, TEAL, Diagram

ROOT = "01-gpu-programming/15-bf16-moe/expert-ownership"
FIGURES = [
    (
        "01-expert-wmma",
        "One wave gathers the routes for expert 0",
        ("Six route IDs", "0  1  2  3  4  5"),
        ("Expert 0", "Keep 0, 3, 4"),
        ("WMMA tile", "3 valid rows of 16"),
        "Route 3 selects token 1, slot 1. Its gate/up result is stored for the down launch.",
    ),
    (
        "02-register-weights",
        "Two lanes stage one token row while weights go to registers",
        ("Lane 6", "Row 3, K = 0 to 7"),
        ("Lane 7", "Row 3, K = 8 to 15"),
        ("A tile in LDS", "One complete row"),
        "Each lane copies eight BF16 values. The WMMA copy plan reads both halves of the row.",
    ),
    (
        "03-fused-expert",
        "One workgroup keeps all 512 intermediate channels",
        ("Gate and up", "32 tiles of 16 columns"),
        ("SwiGLU in LDS", "16 x 512 BF16"),
        ("Down", "128 output tiles"),
        "The barrier follows the last activation tile. Every down tile can then read all 512 columns.",
    ),
    (
        "04-register-gather",
        "Two lanes gather the same 16 values for WMMA",
        ("Compact row 3", "One selected token"),
        ("Lane 3", "K = 0 to 15"),
        ("Lane 19", "K = 0 to 15"),
        "On gfx11 both wave halves need this input row. The aligned path skips the A tile in LDS.",
    ),
]


def main():
    for folder, title, left, middle, right, note in FIGURES:
        d = Diagram(235, title)
        for i, (card, color) in enumerate(
            zip((left, middle, right), (BLUE, GOLD, TEAL))
        ):
            d.card(30 + 315 * i, 74, 270, *card, color)
        if not folder.startswith(("02", "04")):
            for x in [307, 622]:
                d.arrow(x, 117, x + 30, 117)
        d.text(30, 186, note, 17)
        d.save(f"{ROOT}/{folder}/ownership")


if __name__ == "__main__":
    main()
