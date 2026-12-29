"""Convert experimental plans into the measured presets used by the lessons."""

from typing import NamedTuple

from rank import canonical


class _Native(NamedTuple):
    """Convert BF16 activations and compute one or more output channels per subgroup."""

    vec: int
    lanes: int
    buffer: bool = False
    repeat: int = 1
    strip: int = 0
    compact: bool = False
    channels: int = 1
    packed_peak: bool = False
    adjacent: bool = False
    weight_policy: int = 0
    scale_policy: int = 0
    fixed_stride: bool = False
    grid_2d: bool = False
    prefetch: bool = False
    weights_first: bool = False
    local_fence: bool = False
    prefix: int = 0
    early_read: bool = False
    ranges: int = 1
    tail: bool = False
    encoding: int = 0
    rescale: int = 0
    subgroup: int = 0


class _Panel(NamedTuple):
    """Workgroup tile, wave tile and placement of each operand."""

    bm: int
    bn: int
    bk: int
    gm: int
    gn: int
    xor: bool = True
    masked: bool = False
    tie: int = 0
    wide: bool = False
    lane_scale: bool = False
    basis: int = 7
    cluster: int = 1
    sorted_rows: bool = False
    stripe: int = 0
    windows: int = 1
    input_policy: int = 0
    weight_policy: int = 0
    scale_policy: int = 0
    band: int = 0
    unroll: int = 1
    small: bool = False
    ordinary: bool = False
    double: bool = False
    scale_lds: bool = False
    packed: bool = False
    full: bool = False
    reciprocal: bool = False
    rne: bool = False
    fixed_stride: bool = False
    grid_2d: bool = False
    gather: bool = False
    shift: bool = False
    short_store: bool = False
    atomic: bool = False
    skip: int = 0
    trim: int = 0
    pairs: int = 0
    lag: int = 0
    placement: int = 0
    fence: int = 0
    private: int = 0
    transfer: int = 0
    fetch: int = 0
    whole: bool = False
    short: tuple = ()
    local_a: bool = False
    paired_store: bool = False
    cache_scales: bool = False
    ahead: int = 0
    metadata: bool = False
    rowwise: bool = False
    arrange: bool = False
    trans_a: int = 0
    trans_b: int = 0
    stagger: int = 0
    store_policy: int = 0
    extra_buffers: int = 0
    partition: int = 0
    binding: int = 0
    wave_map: int = 0
    bank: bool = False
    issue: int = 0
    min_waves: int = 0
    paired_scales: bool = False
    hold: int = 0
    encoding: int = 0
    vector: int = 0
    rescale: int = 0
    visit: int = 0
    share_scales: int = 0
    slab: int = 0
    fold: int = 0
    vopd: int = 0
    cohort: int = 0
    pipeline: int = 0
    scalar_offset: int = 0
    short_k: int = 0
    complete: int = 0
    scale_storage: int = 0
    scale_rotation: int = 0
    distribution: int = 0
    barrier_loads: int = 0
    row_groups: int = 0
    lookahead: int = 0
    weight_run: int = 0
    paired_reduce: int = 0
    input_plane: int = 0
    weight_plane: int = 0
    adjacent: int = 0
    read_groups: int = 0
    fixed_loop: int = 0
    products: int = 0
    read_order: int = 0
    row_pair: int = 0
    register_pipe: int = 0
    finish_rows: int = 0
    k_pair: int = 0
    row_multiplier: int = 0
    lds_refill: int = 0
    lane_vectors: int = 0


class _Split(NamedTuple):
    """Share K64 chunks among waves and combine the partial sums locally."""

    bm: int
    mode: int
    split: int
    wide: bool = False
    tie: bool = False
    share: bool = False
    buffer: bool = False
    two: bool = False
    pack: bool = False
    contiguous: bool = False
    adaptive: bool = False
    fixed_stride: bool = False
    local_fence: bool = False
    load: int = 0
    original: bool = False
    unrolling: int = 0
    paired_scales: bool = False
    exchange: int = 0
    emit: int = 0
    encoding: int = 0
    rescale: int = 0
    visit: int = 0
    channels: int = 0


def encode(key, width, projection, band=False):
    op, layout = projection
    wide = (op == "striped" and layout.wide) or (
        op == "panel" and bool(layout.pairs & 1 or layout.local_a and not layout.small)
    )
    if not (key or wide or band or (op == "panel" and layout.metadata)):
        return None
    if key >= 17:
        style = key - 16
        return 32, False, wide, 1 << (style % 4), 8 << (style // 8), bool(style & 4)
    use_shuffle, index = divmod((key - 1) % 16, 8)
    threads = (32, 64, 96, 128, 160, 192, 256, 32 * ((width + 255) // 256))
    return threads[index], bool(use_shuffle), wide


def reduction(value, h, down):
    layout = down[1] if down[0] == "panel" else None
    if layout and layout.atomic:
        return None
    count = layout.windows if layout else 1
    assert h % count == 0
    window = h // count
    if 128 <= value < 256 and 9 <= value % 16 <= 14:
        from zero import reduction as masked

        return masked(value, window)
    if 117 <= value < 128:
        from valid import reduction as counted

        return counted(value, window)
    if 9 <= value < 117:
        mode, rest = divmod(value - 9, 12)
        vector = min(2 << (rest % 3), (window & -window) // 32)
        nt = 32 << (rest // 3)
        assert vector >= 2 and mode < 9
        assert mode not in (1, 2, 8) or window % (nt * vector) == 0
        return vector, nt, mode in (3, 4, 5, 6, 8), mode + 1
    width = value or min(8, (h & -h) // 32)
    vector = width % 16
    if count > 1:
        vector = min(vector, (window & -window) // 32)
    if (
        value < 128
        and count == 1
        and not (
            layout and (layout.sorted_rows or layout.stripe or layout.paired_store)
        )
    ):
        return vector, 0, False
    assert window % vector == 0
    return vector, 32 << (width // 16 % 4), bool(width & 64)


def short_tile(layout, gate, shape):
    """Decode the secondary threshold kernel, if one earned a place."""
    bm, _, _, _, _, flags, u = layout
    policy, rows = divmod((u >> 17) & 511, 32)
    if not rows:
        assert not policy
        return ()
    h, i = shape[:2]
    n, k = (i, h) if gate else (h // (flags >> 21 & 63 or 1), i)
    cap = 16 * rows
    assert cap <= bm and not flags & 98304 and not (flags >> 36) & 2047
    bn = 64 if gate else 128
    if n % bn or policy & 4:
        bn //= 2
    bk = 128 if policy & 1 and k % 128 == 0 else 64
    gn = 16 if gate or policy & 8 else 32
    gm = 32 if policy & 2 and cap % 32 == 0 else 16
    while (cap // gm) * (bn // gn) > 16 and bn > gn:
        bn //= 2
    while (cap // gm) * (bn // gn) > 16 and cap % (2 * gm) == 0:
        gm *= 2
    assert n % bn == 0 and cap % gm == 0 and bn % gn == 0
    return cap, bn, bk, gm, gn


def projection(layout, gate, shape=None):
    if layout[0] < 16:
        rows, steps, lanes, mode = layout
        if (gate and mode < 0) or (rows == 0 and mode):
            flags = abs(mode) - 1
            return ("quant_dot" if gate else "quant_sum"), _Native(
                steps,
                lanes,
                bool(flags & 1),
                (1 << (flags // 2 % 4)) if gate else 1,
                (0, 8, 32, 128)[flags // 8 % 4] if gate else 0,
                bool(flags & 32),
                1 << (flags // 64 % 4),
                bool(flags & 256),
                bool(flags & 512),
                flags // 1024 % 8,
                flags // 8192 % 8,
                *(bool(flags & (1 << j)) for j in range(16, 21)),
                flags >> 21 & 7,
                bool(flags >> 24 & 1),
                1 << (flags >> 25 & 3),
                bool(flags >> 27 & 1),
                flags >> 28 & 7,
                flags >> 31 & 7,
            )
        if not rows:
            return "dot_sum", (steps, lanes)
        return "dot", layout
    if len(layout) <= 4:
        bm, key, _ = layout[:3]
        split = layout[3] if len(layout) > 3 else 1
        if key >= 100:
            policy, mode = divmod(key - 100, 4)
            return "striped", _Split(
                bm,
                mode,
                split,
                *(bool(policy & (1 << j)) for j in range(10)),
                policy >> 10 & 7,
                False,
                policy >> 14 & 3,
                bool(policy & (1 << 16)),
                policy >> 17 & 3,
                policy >> 19 & 31,
                policy >> 24 & 7,
                policy >> 27 & 7,
                policy >> 30 & 31,
                policy >> 35 & 15,
            )
        method = key // 10
        return "wave", (bm, key if method == 0 else 4, method, split)
    if len(layout) == 6:
        return "cooperative", layout
    bm, bn, bk, gm, gn, f, u = layout
    if f & 32 or f >> 63 or u >> 126 or u & (1 << 26):
        raise ValueError(f"Unrecognized panel preset {layout!r}")
    fence, transfer = u >> 7 & 3, u >> 11 & 7
    issue = 0
    if fence and not ((u >> 3) & 3):
        issue = 8 * (fence - 1) + transfer + 1
        fence = transfer = 0
    min_waves = 0
    if not (u & ((1 << 62) | (3 << 9) | (3 << 7))):
        min_waves = (0, 7, 8, 9, 10, 11, 12, 14)[transfer]
        transfer = 0
    return "panel", _Panel(
        bm,
        bn,
        bk,
        gm,
        gn,
        bool(f & 4),
        bool(f & 256),
        (0, 8, 4, 2)[f // 512 % 4],
        bool(f & 2048),
        bool(f & 4096),
        (7, 8, 6, 9)[f // 8192 % 4],
        1 << (f // 32768 % 4),
        bool(f & 131072),
        (0, 32, 64, 128, 256, 512, 1024, 2048)[f // 262144 % 8],
        (f >> 21) % 64 or 1,
        (f >> 27) % 8,
        (f >> 30) % 8,
        (f >> 33) % 8,
        (f >> 36) % 2048,
        u & 7,
        bool(f & 128),
        bool(f & 64),
        bool(f & 16),
        bool(f & 2),
        bool(f & 1),
        bool(f & 8),
        *(bool(f & (1 << j)) for j in range(47, 55)),
        (f >> 55) & 3,
        ((f >> 57) & 3) | (((u >> 124) & 3) << 2),
        f >> 59 & 3,
        u >> 3 & 3,
        u >> 5 & 3,
        fence,
        u >> 9 & 3,
        transfer,
        u >> 14 & 3,
        bool(u >> 16 & 1),
        short_tile(layout, gate, shape),
        bool(f >> 61 & 1),
        bool(u >> 27 & 1),
        bool(u >> 28 & 1),
        u >> 29 & 3,
        bool(f >> 62 & 1),
        bool(u >> 31 & 1),
        bool(u >> 32 & 1),
        u >> 33 & 7,
        u >> 36 & 7,
        (u >> 39 & 31) | ((u >> 112 & 31) << 5),
        u >> 44 & 7,
        u >> 47 & 3,
        u >> 49 & 31,
        u >> 54 & 15,
        u >> 58 & 15,
        bool(u >> 62 & 1),
        issue,
        min_waves,
        bool(u >> 63 & 1),
        u >> 64 & 63,
        u >> 70 & 7,
        u >> 73 & 7,
        u >> 76 & 7,
        u >> 79 & 31,
        u >> 84 & 7,
        u >> 87 & 15,
        u >> 91 & 3,
        u >> 93 & 31,
        u >> 98 & 15,
        u >> 102 & 7,
        u >> 105 & 15,
        u >> 109 & 7,
    )


def schedule(plan, shape):
    h, i, _, _ = shape
    g, d, direct, post = canonical(plan)
    assert direct == (g[0] == 1 and d[0] <= 1)
    gate = projection(g, True, shape)
    down = projection(d, False, shape)
    if (g[0] == 1) != (d[0] <= 1):
        # Only the grouped projection has to translate its sorted positions.
        def original(op):
            kind, layout = op
            if kind == "striped":
                return kind, layout._replace(original=True)
            assert kind == "dot" and layout[0] > 1
            return op

        if g[0] == 1:
            down = original(down)
        else:
            gate = original(gate)
    band = gate[0] == "panel" and bool(gate[1].band)
    group, post = divmod(post, 1 << 18)
    front = None
    if group:
        value = group - 1
        front = (128 << (value % 4), bool(value & 4), bool(value & 8))
        if value >> 5:
            front = (*front, 81920 if value & 16 else 16384, value >> 5)
        elif value & 16:
            front = (*front, 81920)
    flags, red = divmod(post, 256)
    token, route = divmod(flags, 32)
    between = encode(route, i, down, band)
    hints = (d[6] >> 117) & 127 if len(d) == 7 else 0
    if hints:
        assert len(between) == 3 and not band
        read, write = divmod(hints, 9)
        assert read < 8
        between = *between, read, write
    return (
        gate,
        down,
        (
            encode(token, h, gate),
            None
            if (gate[0] == "panel" and gate[1].rowwise)
            or (down[0] == "panel" and down[1].hold & 1)
            else between,
            reduction(red, h, down) if d[0] > 0 else None,
            front,
        ),
    )


def family(preset):
    (op, g), (other, d), _ = preset
    if (op == "quant_dot" or (op == "dot" and g[0] == 1)) != (
        other in ("quant_sum", "dot_sum") or (other == "dot" and d[0] == 1)
    ):
        return "one worklist"
    if op == "quant_dot":
        return "fused dot"
    if op == "dot" and g[0] == 1:
        return "strips" if g[3] or (other == "dot" and d[3]) else "direct"
    if op == "dot" or other == "dot":
        return "grouped" if op == other else "dot + WMMA"
    if op in ("panel", "cooperative") or other in ("panel", "cooperative"):
        return "staged WMMA"
    if "striped" in (op, other) or g[3] > 1 or d[3] > 1:
        return "split WMMA"
    return "wave WMMA"


def expanded(preset):
    """Restore fields that a standalone lesson can omit at their defaults."""
    classes = {
        "panel": _Panel,
        "quant_dot": _Native,
        "quant_sum": _Native,
        "striped": _Split,
    }

    def unpack(projection):
        op, tile = projection
        if op in classes:
            return op, classes[op](**tile._asdict())
        return projection

    gate, down, finish = preset
    return unpack(gate), unpack(down), finish


def effective(shape, preset):
    """Drop launch settings that the selected fusion or route count bypasses."""
    m, _, _, _, top = shape
    gate, down, (before, between, reduction, setup) = expanded(preset)
    if setup:
        nt, retain, merged, *limit = setup
        finish = any(getattr(t, "complete", 0) for _, t in (gate, down))
        if not finish and m * top > (limit[0] if limit else 16384):
            setup = None
        else:
            setup = nt, retain and m * top <= nt * 32, merged
            if len(limit) > 1:
                from compact import fits

                mode = limit[1]
                experts = shape[2]
                if not fits(m * top, experts, gate[1][0], down[1][0]):
                    mode &= ~1
                if mode:
                    setup = (*setup, mode)
            # A merged workgroup uses its own thread count. Only the reduction
            # and operand permutation fields remain live for input encoding.
            if merged:
                # A zero style key maps to the final shuffle variant in a
                # merged workgroup. Above the worklist limit the same key
                # takes the separate default conversion.
                if before and len(before) == 6:
                    shuffle = before[4] == 16 and (before[3] != 1 or before[5])
                    before = nt, shuffle, before[2]
                else:
                    before = (nt, *before[1:]) if before else (nt, True, False)
    return gate, down, (before, between, reduction, setup)
