"""Prove vector store coordinates with the real FlyDSL gfx11 partitioners."""

import os

assert os.environ.get("ROCR_VISIBLE_DEVICES") == ""
assert os.environ.get("FLYDSL_GPU_ARCH") == "gfx1151"

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl.compiler.jit_function import _create_mlir_context

from .stores import _tiled_destination


def check(bm, bn, wm, wn, width):
    atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.BFloat16, fx.Float32))
    nstride = 16 * wn
    groups = bn // (nstride * width)
    perm = fx.make_layout((16, wn, width), (width, 16 * width, 1))
    mma = fx.make_tiled_mma(
        atom, fx.make_layout((wm, wn, 1), (1, wm, 0)), permutation=(None, perm, None)
    )
    c = fx.make_view(fx.make_int_tuple((0, 0)), fx.make_identity_layout((bm, bn)))
    b = fx.make_view(fx.make_int_tuple((0, 0)), fx.make_identity_layout((bn, 16)))
    store = fx.make_copy_atom(fx.rocdl.BufferCopy(16 * width, 3), fx.BFloat16)
    src = fx.make_layout((nstride, width, groups), (width, 1, nstride * width))
    dst = fx.make_layout((width, nstride, groups), (nstride, 1, nstride * width))
    read = fx.make_view(fx.make_int_tuple(0), src)
    publish = fx.make_view(fx.make_int_tuple(0), dst)
    cols = [fx.get_scalar(read[i]) for i in range(bn)]
    assert sorted(cols) == list(range(bn))
    assert all(fx.get_scalar(publish[j]) == i for i, j in enumerate(cols))

    # The WMMA tile coordinate and the custom direct-store partition must
    # agree for every lane, including the parity boundary at lanes 15/16.
    seen = set()
    for lane in range(32 * wm * wn):
        t = mma.thr_slice(lane)
        logical = t.partition_C(c)
        weights = t.partition_B(b)
        physical = _tiled_destination(c, lane, wm, wn, width, store)
        for pack in range(groups):
            for j in range(width):
                tile = pack * width + j
                col = cols[lane % 16 + 16 * ((lane // 32) // wm) + tile * nstride]
                assert fx.get_scalar(weights[(0, tile, 0)][0]) == col
                for tm in range(bm // (16 * wm)):
                    for i in range(8):
                        xy = fx.get_leaves(physical[((j, i), tm, pack)])
                        row = (lane // 32 % wm) * 16 + lane % 32 // 16
                        vector = lane // 32 // wm * 16 + lane % 16 + pack * nstride
                        assert tuple(xy) == (
                            row + tm * 16 * wm + 2 * i,
                            vector * width + j,
                        )
                        assert xy[1] == col and col % width == j
                        assert xy == fx.get_leaves(logical[(i, tm, tile)])
                        seen.add(xy)
    assert len(seen) == bm * bn
    print("verified", (bm, bn, wm, wn, width), len(seen), "outputs")


def check_pair(bm):
    """Check both DPP and byte selectors using logical C coordinates."""
    wm = bm // 32
    atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.BFloat16, fx.Float32))
    waves = fx.make_layout((wm, 2, 1), (1, wm, 0))
    perm = fx.make_layout((16, 2, 2), (1, 32, 16))
    mma = fx.make_tiled_mma(atom, waves, permutation=(None, perm, None))
    c = fx.make_view(fx.make_int_tuple((0, 0)), fx.make_identity_layout((bm, 128)))
    lanes = [mma.thr_slice(lane).partition_C(c) for lane in range(64 * wm)]
    seen = set()
    for lane in range(len(lanes)):
        other = lane // 4 * 4 + ((0xB1 >> (2 * (lane % 4))) & 3)
        assert other == lane ^ 1
        select = 0x05040100 if lane % 2 == 0 else 0x03020706
        row = (lane // 32 % wm) * 16 + lane % 32 // 16
        vector = (lane // 32 // wm * 2 + lane % 2) * 8 + lane % 16 // 2
        for j in range(2):
            lo = select >> (16 * j) & 255
            assert lo % 2 == 0 and (select >> (16 * j + 8) & 255) == lo + 1
            source = lanes[other if lo >= 4 else lane]
            for tn in (0, 2):
                for tm in range(bm // (16 * wm)):
                    for i in range(8):
                        xy = fx.get_leaves(source[(i, tm, tn + lo % 4 // 2)])
                        assert tuple(xy) == (
                            row + tm * 16 * wm + 2 * i,
                            (vector + tn * 16) * 2 + j,
                        )
                        seen.add(xy)
    assert len(seen) == bm * 128
    print("verified DPP", (bm, 128, wm, 2, 2), len(seen), "outputs")


if __name__ == "__main__":
    for shape in (
        (128, 128, 4, 2, 4),
        (64, 128, 2, 2, 4),
        (64, 128, 2, 2, 2),
        (64, 128, 4, 1, 8),
        (256, 64, 4, 2, 2),
        (64, 256, 4, 2, 8),
    ):
        with _create_mlir_context(), ir.Location.unknown():
            module = ir.Module.create()
            with ir.InsertionPoint(module.body):
                check(*shape)
    for bm in (64, 128):
        with _create_mlir_context(), ir.Location.unknown():
            module = ir.Module.create()
            with ir.InsertionPoint(module.body):
                check_pair(bm)
