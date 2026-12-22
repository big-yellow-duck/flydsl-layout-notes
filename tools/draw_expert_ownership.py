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
        "02-fused-expert",
        "One workgroup keeps all 512 intermediate channels",
        ("Gate and up", "32 tiles of 16 columns"),
        ("SwiGLU in LDS", "16 x 512 BF16"),
        ("Down", "128 output tiles"),
        "The barrier follows the last activation tile. Every down tile can then read all 512 columns.",
    ),
    (
        "03-expert-tiling",
        "Split 201 route IDs into two windows per expert",
        ("Expert 0", "134 matching routes"),
        ("Block 0", "Routes 0 to 127"),
        ("Block 1", "Routes 128 to 200"),
        "Block 0 packs 85 matches. Block 1 packs 49. Their destination slots are disjoint.",
    ),
    (
        "04-prefill",
        "Compact the busy expert across window boundaries",
        ("Expert 0", "134 matching routes"),
        ("Rows 0 to 127", "8 complete tiles"),
        ("Rows 128 to 133", "1 tile with 6 rows"),
        "The ninth descriptor starts at compact row 128. Read the original route before storing.",
    ),
    (
        "05-persistent",
        "Worker 3 revisits the queue at a stride of 20",
        ("Descriptor 3", "Expert 0"),
        ("Descriptor 23", "Expert 0"),
        ("Descriptor 43", "Expert 1"),
        "The next index is 63. There are 65 populated descriptors, so worker 3 also handles 63.",
    ),
    (
        "06-mega-moe",
        "Keep every slot of a token on the same worker",
        ("Token tile 1", "Tokens 16 to 31"),
        ("Expert loop", "All slots of 16 tokens"),
        ("Local reduction", "Write rows 16 to 31"),
        "The wave reuses its own global contributions. No other block needs to finish first.",
    ),
]


def main():
    for folder, title, left, middle, right, note in FIGURES:
        d = Diagram(235, title)
        for i, (card, color) in enumerate(
            zip((left, middle, right), (BLUE, GOLD, TEAL))
        ):
            d.card(30 + 315 * i, 74, 270, *card, color)
        if not folder.startswith(("03", "04")):
            for x in [307, 622]:
                d.arrow(x, 117, x + 30, 117)
        d.text(30, 186, note, 17)
        d.save(f"{ROOT}/{folder}/ownership")


if __name__ == "__main__":
    main()
