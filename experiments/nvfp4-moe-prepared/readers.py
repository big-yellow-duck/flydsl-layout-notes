"""Build experimental readers from the pinned integrated lesson in a temp directory.

Only the five complete-panel benchmark shapes are supported. The public
checkpoint contract of the lesson is unchanged. The benchmark passes storage
with the original shape and the generated reader views it in physical order.
"""

from common import MOE

# Each entry gives the gate and down layouts and the maximum dot subgroup.
# A plain operand keeps its original K stride. All variants cache both LUTs.
VARIANTS = {
    "cache": ("", "", 32),
    "pair": ("pair", "", 32),
    "weights": ("w128", "w128", 32),
    "scales": ("s128", "s128", 32),
    "gate": ("ws128", "", 32),
    "down": ("", "ws128", 32),
    "both": ("ws128", "ws128", 32),
    "wide": ("ws256", "ws256", 32),
    "short": ("ws64", "ws64", 32),
    "four": ("", "", 4),
    "four_panels": ("ws128", "ws128", 4),
}


def pitch(mode, k):
    if mode in ("", "pair"):
        return k
    return next(t for t in (256, 128, 64) if t <= int(mode.lstrip("ws")) and k % t == 0)


def replace(s, old, new):
    assert s.count(old) == 1, old
    return s.replace(old, new)


def generate(name, h, i):
    if name == "11":
        return MOE.read_text()
    gate, down, cap = VARIANTS[name]
    assert h % 64 == i % 64 == 0
    s = MOE.read_text()
    # Give each layout a distinct compiled symbol, including helper-only edits.
    for stem in (
        "_dot_impl",
        "_wave_impl",
        "_cooperative_impl",
        "_launch_direct_impl",
        "_launch_dot_gate_impl",
        "_launch_wave_impl",
        "_launch_cooperative_impl",
    ):
        s = s.replace(stem, f"{stem}_{name}_{h}_{i}")
    s = replace(
        s,
        "    workspace=None,\n    config=None,",
        "    workspace=None,\n    prepared=None,\n    config=None,",
    )
    # Keep the scratch allocation the same as in 11 for a fair control.
    views = ['    table = storage["palette"] = prepared']
    for label, unit in (("w", 2), ("s", 16)):
        for plane, mode, k in ((1, gate, h), (2, down, i)):
            if label in mode:
                var = f"{label}{plane}"
                views.append(f"    {var} = {var}.view(E,-1,{pitch(mode, k) // unit})")
    s = replace(s, '    table = storage["palette"]', "\n".join(views))
    s = replace(s, "banks = min(E, R)", "banks = E")
    s = replace(s, "tile if R < E else expert", "expert")
    s = replace(
        s,
        "            _launch_palette_impl(g1, g2, table, ids, E, banks, False, stream)\n",
        "",
    )
    s = (
        s[: s.index("            # A sparse global worklist")]
        + s[s.index("            if schedule is Schedule.LONG:") :]
    )
    if cap == 4:
        s = replace(
            s, "min(WAVE if pair else 8, chunks & -chunks)", "min(4, chunks & -chunks)"
        )
    if name == "short":
        # One native scale load per lane. Share two adjacent K64 windows.
        s = replace(
            s,
            "STEPS, HALVES = wave_layout(K)",
            "STEPS, HALVES = 4, (2 if K % 128 == 0 else 1)",
        )
    if not (gate or down):
        return s

    # A logical (column, block) becomes a physical row and a block within
    # that row. The projection and the number of K16 groups are compile-time.
    def mapping(label, col, block, width):
        def coord(mode, k):
            if mode == "pair":
                return f"({col} % N) * 2 + {col} // N", block
            if label not in mode:
                return col, block
            tk = pitch(mode, k)
            span = f"({tk} // ({width}))"
            return (
                f"({col} // 16 * {k // tk} + {block} // {span}) * 16 + {col} % 16",
                f"{block} % {span}",
            )

        return tuple(
            a if a == b else f"({a} if PAIR else {b})"
            for a, b in zip(coord(gate, h), coord(down, i), strict=True)
        )

    # Direct, strip and batched dots read K64 windows.
    s = replace(s, "def _read_group(groups,", "def _read_group(N, PAIR, groups,")
    s = replace(
        s,
        "_read_group(groups, scales_view, column,",
        "_read_group(N, PAIR, groups, scales_view, column,",
    )
    s = replace(
        s,
        "_read_group(\n                    groups,",
        "_read_group(\n                    N, PAIR, groups,",
    )
    s = replace(s, "    coord = (0, None, col, block)\n", "")
    for label, var in [("w", "groups"), ("s", "scales_view")]:
        row, group = mapping(label, "col", "block", "64")
        old = f"fx.slice({var}, coord)"
        assert s.count(old) == 2
        s = s.replace(old, f"fx.slice({var}, (0, None, {row}, {group}))", 1)
    # WMMA may use an expert-local buffer or a whole-projection buffer.
    start = s.index("        coord = (\n", s.index("    def read_group("))
    end = s.index("        if fx.const_expr(WIDE):", start)

    def wave(label):
        row, group = mapping(label, "column", "block", "16 * STEPS")
        return f"(0, None, {row}, {group}) if REBASE else (0, 0, None, expert, {row}, {group})"

    s = s[:start] + f"        source = fx.slice(groups, {wave('w')})\n" + s[end:]
    s = replace(
        s,
        "src = fx.slice(scales_view, coord)",
        f"src = fx.slice(scales_view, {wave('s')})",
    )

    # Cooperative prefill stages K16 at a time before the LDS barriers.
    row, group = mapping("w", "col", "stage", "16")
    s = replace(
        s,
        "source = fx.slice(groups, (0, None, col, stage))",
        f"source = fx.slice(groups, (0, None, {row}, {group}))",
    )
    row, group = mapping("s", "col", "stage", "16")
    s = replace(
        s,
        "keys[idx] = scale_rows[col, stage]",
        f"keys[idx] = scale_rows[{row}, {group}]",
    )
    return s
