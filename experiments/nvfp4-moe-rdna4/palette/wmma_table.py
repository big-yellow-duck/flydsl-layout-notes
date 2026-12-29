"""Apply prepared scale lookups to the frozen tiled WMMA projections.

Only the scale lookup, the allocation of an optional shared row and the
matching expert epilogue change. Check the base digest before rewriting it.
"""

import argparse
from pathlib import Path

from common import digest

from cases import PLANS


def replace(block, old, new, count=1):
    if block.count(old) != count:
        raise ValueError(f"Unexpected number of occurrences of {old!r}")
    return block.replace(old, new)


def make_source(path, target, *, fused=False):
    if digest(path) != PLANS["source"]:
        raise ValueError("Need the recorded panel source")
    text = path.read_text()
    prefix, rest = text.split("def _panel_impl(", 1)
    body, suffix = rest.split("def _hold_impl(", 1)
    body = inject(body, False)
    if fused:
        before, commit = prefix.split("def _commit_impl(", 1)
        committed, after = commit.split("def _launch_commit_impl(", 1)
        prefix = (
            before
            + "def _commit_impl("
            + inject(committed, True)
            + "def _launch_commit_impl("
            + after
        )
        # A second producer has its own low-order flags. The table marker
        # above them must not activate the short-tile split.
        prefix = replace(
            prefix, "or not tile[6] >> 260:", "or not ((tile[6]>>260)&1048575):"
        )
    suffix = replace(
        suffix,
        '    out=None, workspace=None, config=None, activation="silu",',
        '    out=None, workspace=None, config=None, activation="silu", tables=(None,None),',
    )
    suffix = replace(
        suffix,
        "    plan = config or Plan()",
        """    plan = config or Plan()
    for j,tile in enumerate((plan.gate,plan.down)):
        if len(tile)==7 and (tile[6]>>280)&3:
            target=tables[j]
            check_buffer("palette",target,(e,256),torch.float32,x.device,buffers)
            buffers[f"palette{j}"]=target
            if j:
                g2=target.view(-1)
            else:
                g1=target.view(-1)""",
    )
    result = prefix + "def _panel_impl(" + body + "def _hold_impl(" + suffix
    compile(result, "panels", "exec")
    target.write_text(result)


def inject(body, fused):
    statement = "    BM, BN, BK, GM, GN, FLAGS, UNROLL = " + (
        "TILE" if fused else "LAYOUT"
    )
    body = replace(body, statement, statement + "\n    PALETTE=(UNROLL>>280)&3")
    body = replace(
        body,
        "fx.get_scalar(factors.shape)",
        "(fx.get_scalar(factors.shape)//(256 if PALETTE else 1))",
        3 if fused else 2,
    )
    body = replace(
        body,
        "    alloc = fx.SharedAllocator()",
        """    alloc = fx.SharedAllocator()
    owner_index=fx.make_rmem_tensor(1,fx.Int32)
    if fx.const_expr(PALETTE):
        if fx.const_expr(PALETTE==2):
            local_table=alloc.allocate(fx.Array[fx.Float32,256,16]).peek().view(fx.make_layout(256,1))
        if fx.const_expr(PALETTE==3):
            global_table=fx.flat_divide(fx.rocdl.make_buffer_tensor(factors,max_size=False),(1,))
            table_copy=fx.make_copy_atom(fx.rocdl.BufferCopy32b(0),fx.Float32)
    def set_owner(index,owner):
        index[0]=owner*256
    def stage_table(target,owner):
        for part_key in fx.range_constexpr((256+NT-1)//NT):
            dest=tid+part_key*NT
            if dest<256:
                target[dest]=factors[owner*256+dest]
        sync()""",
    )
    body = replace(
        body,
        """    def read_scale(word,index):
        if fx.const_expr(CVT_PAIR):""",
        """    def read_key(key):
        if fx.const_expr(PALETTE==1):
            return factors[owner_index[0]+key]
        elif fx.const_expr(PALETTE==2):
            return local_table[key]
        elif fx.const_expr(PALETTE==3):
            dst=fx.make_rmem_tensor(1,fx.Float32)
            fx.copy(table_copy,fx.slice(global_table,(None,owner_index[0]+key)),dst)
            return dst[0]
        else:
            return _scale_value(key)

    def read_scale(word,index):
        if fx.const_expr(PALETTE):
            return read_key(fx.Int32((word>>(index*8))&255))
        elif fx.const_expr(CVT_PAIR):""",
    )
    body = replace(body, "_scale_value(active_s[", "read_key(active_s[", 5)
    body = replace(body, "_scale_value(old_s[", "read_key(old_s[")
    body = replace(
        body, "scale = _scale_lane(fx.Uint32(sw[", "scale = read_scale(fx.Uint32(sw["
    )
    body = replace(
        body,
        "        factor = fx.Float32(1.) if FOLD>=2 else factors[expert]",
        """        if fx.const_expr(PALETTE):
            set_owner(owner_index,expert)
            if fx.const_expr(PALETTE==2):
                stage_table(local_table,expert)
        factor = fx.Float32(1.) if PALETTE or FOLD>=2 else factors[expert]""",
    )
    return body


def eligible(tile):
    if len(tile) != 7:
        return False
    f, u = tile[-2:]
    # A different down epilogue can already incorporate the expert scale.
    return not (
        u >> 260
        or u >> 236 & 255
        or u >> 17 & 511
        or u >> 64 & 63
        or u >> 91 & 3
        or u >> 148 & 15
        or f >> 62
        or f >> 36 & 2047
        or f & 32
        or u >> 98 & 15
    )


def mark(tile, mode):
    if not mode:
        return tile
    if mode not in (1, 2, 3) or not eligible(tile):
        raise ValueError("Only single-stage WMMA layouts can consume a table")
    return (*tile[:6], tile[6] | mode << 280)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--fused", action="store_true")
    args = p.parse_args()
    make_source(args.source, args.out, fused=args.fused)
