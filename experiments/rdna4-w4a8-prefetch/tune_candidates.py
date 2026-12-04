"""Bounded, shape-aware search for lesson 12's prepared-forward schedules.

The pinned AITER #8835 W4A16 tuner starts from the incumbent and three nearby
shipped schedules, then tunes strategy, cache hints, and traversal in stages.
Here the strategy phase also samples RDNA 4 tile, wave, and staging families.
The lesson validator is the authority on which configurations can run.
"""

from collections import Counter, deque
from dataclasses import replace
from itertools import product
from math import log2

TILES = (16, 32, 64, 128, 256)
WAVE_GRIDS = (
    (1, 1),
    (1, 2),
    (2, 1),
    (1, 4),
    (2, 2),
    (4, 1),
    (1, 8),
    (2, 4),
    (4, 2),
    (8, 1),
)
STAGES = (16, 32, 64, 128)
B_LAYOUTS = ("padding", "fragment", "baseline", "padding_swizzle")
PLACEMENTS = ((True, False), (True, True), (False, True), (False, False))


def _ceildiv(value, unit):
    return (value + unit - 1) // unit


def _block_shape(config):
    return (
        config.group_tile_m * config.wave_groups_m,
        config.group_tile_n * config.wave_groups_n,
    )


def _legal(lesson, shape, config):
    try:
        lesson.validate_config(config, shape)
    except ValueError:
        return False
    return True


def _register_estimate(config):
    # A direct path retains both A stages. B retains packed words, folded
    # scale bytes, and decoded values when bypassing LDS.
    stage_steps = config.stage_k // 16
    a_rows = config.group_tile_m // (16 * config.waves_per_group_m)
    b_cols = config.group_tile_n // (16 * config.waves_per_group_n)
    a_stage = (
        4 * stage_steps * a_rows
        if config.left_in_registers
        else config.group_tile_m * config.stage_k // (4 * config.compute_threads)
    )
    b_stage = (
        4 * stage_steps * b_cols
        if config.right_in_registers
        else config.group_tile_n * config.stage_k // (4 * config.compute_threads)
    )
    return config.accumulator_values + a_stage + b_stage


def _eligible(lesson, shape, config):
    if not _legal(lesson, shape, config):
        return False
    if getattr(config, "lds_buffers", 1) > 1 and (
        not config.lds_bytes or shape[2] <= config.stage_k * config.split_k
    ):
        return False
    stages = _ceildiv(shape[2], config.stage_k)
    return (config.split_k - 1) * _ceildiv(stages, config.split_k) < stages


def _panel_modes(tm, tn, wm, wn):
    if (wm > 1 and tm > 16 * wm) or (wn > 1 and tn > 16 * wn) or (wm > 1 and wn > 1):
        return (False, True)
    return (False,)


def _tile_options(extent):
    # Include one padded tile for non-power-of-two extents, such as N=96.
    padded = 1 << (extent - 1).bit_length()
    return tuple(tile for tile in TILES if tile <= max(16, padded))


def _wave_shapes():
    for wm, wn in WAVE_GRIDS:
        yield wm, wn, 1, 1
    for gm, gn in WAVE_GRIDS[1:]:
        # Independent groups use subgroup LDS barriers and each run one wave.
        yield 1, 1, gm, gn


def _strategy_grid(lesson, shape, cu_count):
    m, n, _ = shape
    for tm, tn in product(_tile_options(m), _tile_options(n)):
        for wm, wn, gm, gn in _wave_shapes():
            bm, bn = tm * gm, tn * gn
            if tm % (16 * wm) or tn % (16 * wn):
                continue
            blocks = _ceildiv(m, bm) * _ceildiv(n, bn)
            split = 1 if blocks >= cu_count else 2 if 2 * blocks >= cu_count else 4
            for stage, (left, right) in product(STAGES, PLACEMENTS):
                for layout, panels in product(
                    ("padding",) if right else B_LAYOUTS, _panel_modes(tm, tn, wm, wn)
                ):
                    yield lesson.Config(
                        group_tile_m=tm,
                        group_tile_n=tn,
                        stage_k=stage,
                        waves_per_group_m=wm,
                        waves_per_group_n=wn,
                        wave_groups_m=gm,
                        wave_groups_n=gn,
                        k_unroll={16: 4, 32: 4, 64: 2, 128: 2}[stage],
                        split_k=split,
                        left_in_registers=left,
                        right_in_registers=right,
                        b_lds_layout=layout,
                        panel_waves=panels,
                    )


def _geometry(config):
    return (
        config.group_tile_m,
        config.group_tile_n,
        config.waves_per_group_m,
        config.waves_per_group_n,
        config.wave_groups_m,
        config.wave_groups_n,
    )


def _families(config):
    tm, tn, wm, wn, gm, gn = _geometry(config)
    placement = (config.left_in_registers, config.right_in_registers)
    b_layout = None if config.right_in_registers else config.b_lds_layout
    return (
        ("tile_m", tm),
        ("tile_n", tn),
        ("wave_grid", wm, wn),
        ("wave_groups", gm, gn),
        ("stage", config.stage_k),
        ("split", config.split_k),
        ("placement", *placement),
        ("b_layout", b_layout),
        ("panels", config.panel_waves),
        ("tile_pair", tm, tn),
        ("stage_placement", config.stage_k, *placement),
        ("layout_panels", b_layout, config.panel_waves),
    )


def _shape_cost(config, shape, cu_count):
    m, n, k = shape
    bm, bn = _block_shape(config)
    rows, cols = _ceildiv(m, bm), _ceildiv(n, bn)
    grid = rows * cols * config.split_k
    padding = rows * bm * cols * bn / (m * n)
    occupancy = min(1.0, grid / cu_count)
    split_traffic = (config.split_k - 1) * min(1.0, 128 * m / k)
    lds_fraction = config.lds_bytes / 65536
    registers = _register_estimate(config) / 224
    return log2(padding / occupancy) + split_traffic + lds_fraction + 0.5 * registers


def _select_coverage(pool, existing, shape, cu_count, target):
    selected = list(existing)
    coverage = Counter(family for config in selected for family in _families(config))
    pool = {
        config: (_families(config), _shape_cost(config, shape, cu_count))
        for config in dict.fromkeys(pool)
        if config not in existing
    }

    def priority(config):
        families, cost = pool[config]
        frequency = sum(1 / (1 + coverage[family]) for family in families[:9])
        pair_frequency = sum(1 / (1 + coverage[family]) for family in families[9:])
        return frequency + 0.25 * pair_frequency - 0.35 * cost

    while pool and len(selected) < target:
        config = max(pool, key=priority)
        families, _ = pool.pop(config)
        selected.append(config)
        coverage.update(families)
    return selected


def _seed_neighbors(config):
    for stage in STAGES:
        yield replace(config, stage_k=stage)
    for split in (1, 2, 4):
        yield replace(config, split_k=split)
    for left, right in PLACEMENTS:
        for layout in ("padding",) if right else ("padding", "fragment"):
            yield replace(
                config,
                left_in_registers=left,
                right_in_registers=right,
                b_lds_layout=layout,
            )
    yield replace(config, panel_waves=not config.panel_waves)


def _wide_challengers(lesson, shape):
    m, n, _ = shape
    m_other = min(64, _tile_options(m)[-1])
    n_other = min(64, _tile_options(n)[-1])
    if m >= 256 and n >= 256:
        # Probe 256 accumulators per lane once even when the pressure score
        # prefers a smaller tile. Both operands use LDS to save registers.
        yield lesson.Config(
            group_tile_m=256,
            group_tile_n=256,
            waves_per_group_m=4,
            waves_per_group_n=2,
            stage_k=32,
            k_unroll=1,
            split_k=1,
            left_in_registers=False,
            panel_waves=True,
            b_lds_layout="fragment",
        )
    if m >= 256:
        yield lesson.Config(
            group_tile_m=256,
            group_tile_n=n_other,
            waves_per_group_m=8,
            waves_per_group_n=1,
            stage_k=64,
            k_unroll=2,
            split_k=1,
            left_in_registers=False,
            b_lds_layout="fragment",
        )
    if n >= 256:
        yield lesson.Config(
            group_tile_m=m_other,
            group_tile_n=256,
            waves_per_group_n=8,
            stage_k=64,
            k_unroll=2,
            split_k=1,
            right_in_registers=False,
            b_lds_layout="padding",
        )


def strategy_candidates(
    lesson, shape, incumbent, warm_starts=(), *, cu_count=32, limit=32
):
    """Keep valid seeds verbatim, then add nearby and diverse legal strategies."""
    seeds = tuple(
        config
        for config in dict.fromkeys((incumbent, *warm_starts))
        if _legal(lesson, shape, config)
        and (getattr(config, "lds_buffers", 1) == 1 or _eligible(lesson, shape, config))
    )
    local = (
        candidate
        for seed in seeds
        for candidate in _seed_neighbors(seed)
        if _eligible(lesson, shape, candidate)
    )
    nearby = _select_coverage(
        local, seeds, shape, cu_count, max(len(seeds), limit // 3)
    )
    for config in _wide_challengers(lesson, shape):
        if (
            len(nearby) < limit
            and config not in nearby
            and _eligible(lesson, shape, config)
        ):
            nearby.append(config)
    pool = (
        config
        for config in _strategy_grid(lesson, shape, cu_count)
        if _eligible(lesson, shape, config)
    )
    return _select_coverage(pool, nearby, shape, cu_count, limit)


def _schedule_neighbors(config):
    for split in (2, 1, 4):
        yield replace(config, split_k=split)
    for unroll in (1, 2, 4, 8, 16):
        if unroll * config.stage_k <= 1024:
            yield replace(config, k_unroll=unroll)
    for stage in (*STAGES, 256):
        yield replace(
            config, stage_k=stage, k_unroll=min(config.k_unroll, 1024 // stage)
        )


def _cache_neighbors(config):
    for modifier in (0, 1, 2, 4, 6, 3, 5, 7):
        yield replace(config, right_cache_modifier=modifier)
        yield replace(config, left_cache_modifier=modifier)


def _layout_neighbors(config, shape):
    bm, _ = _block_shape(config)
    rows = _ceildiv(shape[0], bm)
    for width in dict.fromkeys(min(rows, width) for width in (1, 2, 4, 8)):
        yield replace(config, traversal_group_m=width)
    for layout in B_LAYOUTS if not config.right_in_registers else ():
        yield replace(config, b_lds_layout=layout)
    if len(_panel_modes(*_geometry(config)[:4])) > 1:
        yield replace(config, panel_waves=not config.panel_waves)


def _geometry_neighbors(config):
    for axis in ("m", "n"):
        field = "group_tile_" + axis
        value = getattr(config, field)
        for tile in (value * 2, value // 2):
            if tile in TILES:
                yield replace(config, **{field: tile})
    for wm, wn in WAVE_GRIDS:
        yield replace(
            config,
            waves_per_group_m=wm,
            waves_per_group_n=wn,
            wave_groups_m=1,
            wave_groups_n=1,
        )
    for gm, gn in WAVE_GRIDS[1:]:
        yield replace(
            config,
            waves_per_group_m=1,
            waves_per_group_n=1,
            wave_groups_m=gm,
            wave_groups_n=gn,
        )


def _interleave(groups):
    pending = deque(iter(group) for group in groups)
    while pending:
        group = pending.popleft()
        config = next(group, None)
        if config is not None:
            yield config
            pending.append(group)


def refine_candidates(lesson, shape, ranked, *, seen=(), cu_count=32, limit=20):
    """Probe cache, traversal, schedule and geometry around measured finalists."""
    del cu_count
    finalists = {}
    ranked = tuple(ranked)
    for config in ranked:
        finalists.setdefault(_geometry(config), config)
    leaders = tuple(finalists.values())[:3]
    if not leaders or limit <= 0:
        return []

    buffering = (
        replace(c, lds_buffers=3 - c.lds_buffers)
        for c in leaders
        if hasattr(c, "lds_buffers")
    )
    schedule = _interleave(_schedule_neighbors(config) for config in leaders)
    cache = _cache_neighbors(leaders[0])
    layout = _interleave(_layout_neighbors(config, shape) for config in leaders)
    geometry = _interleave(_geometry_neighbors(config) for config in leaders)
    tested = set(seen) | set(ranked)
    selected = []
    for config in _interleave((buffering, schedule, layout, cache, geometry)):
        if config in tested or not _eligible(lesson, shape, config):
            continue
        tested.add(config)
        selected.append(config)
        if len(selected) >= limit:
            break
    return selected
