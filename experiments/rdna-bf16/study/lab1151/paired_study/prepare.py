"""Isolated launcher adapter for the measured cyclic-offset hybrid experiment."""

from dataclasses import replace

from lab1100.rdna_linear.paired import _wmma
from lab1100.rdna_linear.paired import prepare as existing
from lab1100.rdna_linear.projection import WMMAScheduleConfig
from lab1151.rdna_linear.hybrid_pair import prepare as hybrid


def prepare(shape, spec):
    cfg = spec["config"]
    if cfg["kernel"] == "staggered_pair":
        from lab1151.paired_study.split_order import prepare as staggered

        return staggered(shape, spec)
    if cfg["kernel"] == "interleaved_waves":
        from lab1151.paired_study.interleave import prepare as interleave

        return interleave(shape, spec)
    if cfg["kernel"] == "ordered_waves":
        from lab1151.paired_study.waves import prepare as waves

        return waves(shape, spec)
    if cfg["kernel"] != "hybrid_pair":
        return existing(shape, spec)
    # Keep the installed guard unchanged. Reuse the exact same launch code,
    # replacing only the main projection's checked WMMA parameters.
    mat = WMMAScheduleConfig(**cfg["main"])
    if not (
        0 <= mat.rotate <= 8
        and mat.rotate_axis == 0
        and mat.group_tile_n in (16, 32, 64, 128)
    ):
        raise ValueError("Unsupported cyclic hybrid geometry")
    plain = {
        "config": {**cfg, "main": {**cfg["main"], "rotate": 0}},
        "order": spec["order"],
    }
    plan = hybrid(shape, plain)
    tag, (unshifted, dot), *dims = plan.args
    m, n, _, k, *_ = shape
    _, shifted, *_ = _wmma(m, k, mat, n)
    assert unshifted[:13] == shifted[:13] and unshifted[15:] == shifted[15:]
    return replace(plan, args=(tag, (shifted, dot), *dims))
