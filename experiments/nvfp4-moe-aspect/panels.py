"""Specialize the integrated lesson's two projection readers for complete panels."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREPARED = HERE.parent / "nvfp4-moe-prepared"
sys.path.insert(0, str(PREPARED))

from common import MOE, module
from readers import replace

# The first grid varies I at fixed H, and vice versa. Keep the second set
# out of selection, including two new scales of H/I = 4 and three of H/I = 2.
TRAIN = [(h, i) for h in (1536, 2048, 2304) for i in (512, 768, 1024, 1152)]
TEST = [(2560, 640), (2816, 704), (3072, 1536), (1792, 896), (1920, 960), (2048, 640)]
TILES = [(n, k) for n in (16, 32, 64) for k in (64, 128, 256)] + [(8, 128), (128, 128)]
E, TOP = 128, 8
TOKENS = (8, 632)


def layouts(n, k):
    return {
        "native": (1, k),
        **{f"{tn}x{tk}": (tn, tk) for tn, tk in TILES if n % tn == 0 and k % tk == 0},
    }


def source(tn, tk):
    s = MOE.read_text()
    # Coordinate-only changes in a helper also need distinct JIT symbols.
    for name in ["_launch_wave_impl", "_launch_direct_impl", "_dot_impl", "_wave_impl"]:
        s = s.replace(name + "(", name + f"_panel{tn}x{tk}(")
    # Even short batches use a persistent bank for every expert. Lesson
    # 11's original direct reader indexes a transient table by route.
    s = replace(s, "tile if R < E else expert", "expert")
    if tn == 0:
        return s
    s = replace(s, "def _read_group(groups,", "def _read_group(K, groups,")
    s = replace(
        s,
        "_read_group(groups, scales_view, column,",
        "_read_group(K, groups, scales_view, column,",
    )
    s = replace(
        s,
        "_read_group(\n                    groups,",
        "_read_group(\n                    K, groups,",
    )
    s = replace(
        s,
        "    coord = (0, None, col, block)",
        f"""    row = (col // {tn} * (K // {tk}) + block // {tk // 64}) * {tn} + col % {tn}
    coord = (0, None, row, block % {tk // 64})""",
    )
    start = s.index("        coord = (\n", s.index("    def read_group("))
    if tk == 64:
        # Preserve the WMMA K128 issue pattern when it crosses a K64
        # boundary. Fetch the two keys groups separately as 32-bit words.
        end = s.index("    palette_rows = fx.flat_divide", start)
        s = (
            s[:start]
            + f"""        dest = fx.flat_divide(octets, (16,))
        keys = fx.flat_divide(codes, (4,))
        for j in fx.range_constexpr(STEPS // 4):
            row = (column // {tn} * (K // 64) + block * (STEPS // 4) + j) * {tn} + column % {tn}
            coord = (0, None, row, 0) if REBASE else (0, 0, None, expert, row, 0)
            pieces = fx.flat_divide(fx.slice(groups, coord), (16,))
            for part in fx.range_constexpr(2):
                fx.copy(load_w, fx.slice(pieces, (None, part)), fx.slice(dest, (None, 2 * j + part)))
            fx.copy(load_s, fx.slice(scales_view, coord), fx.slice(keys, (None, j)))

"""
            + s[end:]
        )
        begin = s.index("def _wave_impl")
        end = s.index("def _launch_wave_impl", begin)
        wave = (
            s[begin:end]
            .replace("1, 8 * STEPS))", "1, 32))")
            .replace("1, STEPS))", "1, 4))")
        )
        wave = replace(
            wave,
            "fx.rocdl.BufferCopy64b if STEPS == 8 else fx.rocdl.BufferCopy32b",
            "fx.rocdl.BufferCopy32b",
        )
        s = s[:begin] + wave + s[end:]
    else:
        end = s.index("        source = fx.slice(groups, coord)", start)
        s = (
            s[:start]
            + f"""        count = {tk} // (16 * STEPS)
        row = (column // {tn} * (K // {tk}) + block // count) * {tn} + column % {tn}
        sub = block % count
        coord = (0, None, row, sub) if REBASE else (0, 0, None, expert, row, sub)
"""
            + s[end:]
        )
    return s


def build(folder):
    native = module(folder / "stock.py", MOE.read_text())

    def launches(mod, suffix):
        return {
            t: mod[("_launch_direct_impl" if t == 8 else "_launch_wave_impl") + suffix]
            for t in TOKENS
        }

    cached = module(folder / "cached.py", source(0, 0))
    options = {"native": launches(cached, "_panel0x0")}
    for n, k in TILES:
        key = f"{n}x{k}"
        mod = module(folder / f"p{key}.py", source(n, k))
        options[key] = launches(mod, "_panel" + key)
    return native, options
