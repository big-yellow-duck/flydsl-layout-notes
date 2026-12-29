"""Render the two NVFP4 lookups for expert 1, group 0."""

from draw_lesson_visuals import BLUE, GOLD, TEAL, Diagram
from draw_wave_tiles import describe


def main():
    d = Diagram(457, "One memory row serves all 16 weights")
    describe(
        d,
        "Expert 1 loads row 48. Both nibbles of 0xD5 select entry 5 with opposite signs.",
    )
    d.card(32, 74, 268, "Expert 1", "Tensor scale = 0.25", BLUE)
    d.arrow(308, 117, 342, 117)
    d.card(350, 74, 258, "Scale byte 0x30", "Key 48, multiplier 0.5", BLUE)
    d.arrow(617, 117, 652, 117)
    d.card(660, 74, 268, "Load 16 bytes", "palette[1, 48, :]", TEAL)
    d.text(32, 181, "Register contents shown as BF16 values in magnitude order", 20)
    for index, value in enumerate(
        ["0", "0.0625", "0.125", "0.1875", "0.25", "0.375", "0.5", "0.75"]
    ):
        x = 32 + index * 112
        d.text(x + 10, 219, f"index {index}", 17)
        d.cell(x, 247, value, GOLD if index == 5 else TEAL, 112)
    d.text(
        32,
        309,
        "The low three bits select index 5 twice. Bit 3 toggles the BF16 sign.",
        19,
    )
    d.card(32, 355, 268, "Packed byte 0xD5", "Low 0x5, high 0xD", BLUE)
    d.card(350, 355, 258, "0x5 = 0101", "k = 0     +0.375", GOLD)
    d.card(660, 355, 268, "0xD = 1101", "k = 1     −0.375", GOLD)
    d.save(
        "01-gpu-programming/14-quantized-matmul/nvfp4/rdna3/format/08-expert-palettes/two-lookups"
    )


if __name__ == "__main__":
    main()
