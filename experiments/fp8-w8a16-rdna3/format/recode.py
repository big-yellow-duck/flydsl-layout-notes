"""One byte per finite E4M3FN element. Benchmark only, all packing in Torch."""

import runpy
from pathlib import Path

import torch
from standalone import LESSONS

SOURCE = LESSONS / "w8a16/03-dispatch/solution.py"
VARIANTS = ("raw", "finite", "half", "rotated", "paired", "exact")

# Two half converts are exact for E4M3FN/256, even for the smallest subnormal.
CONVERT = """
def _to_pair(bits):
    a = (bits & 65535).to(fx.Uint16).bitcast(fx.Float16).to(fx.Float32)
    b = (bits >> 16).to(fx.Uint16).bitcast(fx.Float16).to(fx.Float32)
    return _perm(b.bitcast(fx.Uint32), a.bitcast(fx.Uint32), 0x07060302)
"""
HALF = """
def _expand(word):
    top = fx.Uint32(0x80808080)
    hi = (word & top) | ((word >> 1) & 0x3F3F3F3F)
    lo = (word << 7) & top
    return _to_pair(_perm(hi, lo, 0x05010400)), _to_pair(_perm(hi, lo, 0x07030602))
"""
ROTATED = """
def _expand(word):
    hi = word & fx.Uint32(0xBFBFBFBF)
    lo = (word << 1) & fx.Uint32(0x80808080)
    return _to_pair(_perm(hi, lo, 0x05010400)), _to_pair(_perm(hi, lo, 0x07030602))
"""
PAIRED = """
def _expand(word):
    left = word & fx.Uint32(0xBF80BF80)
    right = ((word & 0x003F003F) << 8) | ((word & 0x40404040) << 1)
    return _to_pair(left), _to_pair(right)
"""


PANEL = """
def _panels(view,n,k,bn,bk,pn,pk):
    # Physical order [n//pn,k//pk,pn,pk]. Group each logical tile axis
    # or its outer grid axis wherever a panel boundary splits its stride.
    if bn >= pn:
        rows,row_steps=(pn,bn//pn),(pk,pn*k)
        groups,group_steps=n//bn,bn*k
    else:
        rows,row_steps=bn,pk
        groups,group_steps=(pn//bn,n//pn),(bn*pk,pn*k)
    if bk >= pk:
        cols,col_steps=(pk,bk//pk),(1,pn*pk)
        chunks,chunk_steps=k//bk,pn*bk
    else:
        cols,col_steps=bk,1
        chunks,chunk_steps=(pk//bk,k//pk),(bk,pn*pk)
    layout=fx.make_layout((rows,cols,groups,chunks),(row_steps,col_steps,group_steps,chunk_steps))
    return fx.make_view(fx.get_iter(view),layout)
"""


def _split(name):
    base, *dims = name.split("_")
    if base not in (*VARIANTS, "bridge") or len(dims) not in (0, 2):
        raise ValueError(name)
    if not dims:
        return base, None
    rows, width = map(int, dims)
    if rows not in (4, 16, 128) or width not in (64, 128, 512):
        raise ValueError("unsupported panel dimensions")
    return base, (rows, width)


def prepare(name, b, s):
    """Validate once. The returned bytes and scale are specific to this reader."""
    base, panel = _split(name)
    if (
        b.ndim != 2
        or b.dtype not in (torch.float8_e4m3fn, torch.uint8)
        or not b.is_contiguous()
    ):
        raise ValueError("expected contiguous E4M3FN or uint8 rows")
    if s.dtype != torch.float32:
        raise ValueError("expected FP32 scale")
    x = b.view(torch.uint8)
    if base != "raw" and ((x & 127) == 127).any().item():
        raise ValueError("finite E4M3FN required")
    if base in ("half", "rotated", "paired"):
        s = s * 256.0
        if not s.isfinite().all().item():
            raise ValueError("adjusted scale overflow")
    if base == "rotated":
        # Keep the sign and rotate the seven magnitude bits to the right once.
        x = (x & 128) | ((x & 126) >> 1) | ((x & 1) << 6)
    if base in ("paired", "exact"):
        # In each 16-bit lane place one half in bits 15 and 13:7.
        # Fill its unused bits 14, 6 and 5:0 with the second code.
        groups = x.view(-1, 4)
        first, second = groups[:, :2], groups[:, 2:]
        out = torch.empty_like(groups)
        out[:, 1::2] = (first & 128) | ((first & 126) >> 1) | ((second & 128) >> 1)
        out[:, 0::2] = ((first & 1) << 7) | ((second & 1) << 6) | ((second & 126) >> 1)
        x = out.view_as(x)
    if panel:
        rows, width = panel
        n, k = x.shape
        if n % rows or k % width:
            raise ValueError("partial panels are unsupported")
        x = (
            x.view(n // rows, rows, k // width, width)
            .transpose(1, 2)
            .contiguous()
            .view(n, k)
        )
    return x, s


def build(name, root):
    """Specialize only the decoder and B view in a temporary dispatcher copy."""
    base, panel = _split(name)
    if name == "raw":
        return runpy.run_path(str(SOURCE))["matmul_fp8"]
    src = SOURCE.read_text().split("def solve():")[0]
    start = src.index("def _expand(")
    end = src.index("def _dot2(")
    if base == "finite":
        # Control for dropping only the NaN repair.
        src = (
            src[: src.index("    # 0x7f", start)]
            + src[src.index("    return _perm(hi, lo, 0x05010400)", start) :]
        )
    elif base != "raw":
        convert = CONVERT
        if base in ("exact", "bridge"):
            convert = convert.replace(".to(fx.Float32)\n", ".to(fx.Float32) * 256.0\n")
        expand = {
            "bridge": HALF,
            "half": HALF,
            "rotated": ROTATED,
            "paired": PAIRED,
            "exact": PAIRED,
        }[base]
        src = src[:start] + convert + expand + "\n\n" + src[end:]
    if panel:
        rows, width = panel
        old = "    b_block_tiles = fx.flat_divide(b_global_view, (BLOCK_N, STAGE_K))"
        if src.count(old) != 2:
            raise RuntimeError("expected both dot and WMMA B views")
        new = f"""    n = fx.size(b.shape[0]).to_py_value()
    b_block_tiles = _panels(b_global_view, n, k, BLOCK_N, STAGE_K, {rows}, {width})"""
        src = src.replace(old, new)
        src = src.replace("def _expand(", PANEL + "\n\ndef _expand(")
    path = Path(root) / f"{name}.py"
    path.write_text(src)
    return runpy.run_path(str(path))["matmul_fp8"]
