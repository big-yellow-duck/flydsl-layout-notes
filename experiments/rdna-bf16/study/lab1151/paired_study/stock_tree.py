"""Identify the K16 start for each block of 16 BF16 columns on the local APU.

Use the device-calibrated signature from shared_determinism/m8_order.py.
A response that does not match the entire circular signature has no assigned
rotation. Each proposed rotation is then checked on non-cancelling inputs.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from vllm.config import VllmConfig, set_current_vllm_config

from common import dispatch, layer
from probe import capture


def trial(sid, m, w):
    n, k = w.shape
    x = w.new_empty((m, k))
    stock = dispatch("vllm")
    direct = dispatch(
        {
            "kernel": "prefetch",
            "group_tile_m": 16,
            "group_tile_n": 16,
            "waves_m": 1,
            "waves_n": 1,
            "stage_k": 64,
            "stages": 1,
            "schedule": 0,
            "pad": -1,
            "group_m": 1,
            "right_cache_modifier": 0,
        }
    )
    graph, ref = capture(lambda: stock(x, w))
    other, out = capture(lambda: direct(x, w))
    w.zero_()
    x.fill_(1)
    rotations = k // 16
    observed = w.new_empty((rotations, n // 16))
    if m > 16:
        row_tiles = w.new_empty((rotations, (m + 15) // 16, n // 16))
    known = w.new_empty((rotations,))
    vary = torch.zeros(3, dtype=torch.int32, device=x.device)
    for i in range(rotations):
        w[:, 16 * i].fill_(2**30)
        w[:, 16 * ((i + 1) % rotations)].fill_(-(2**30))
        w[:, 16 * ((i - 1) % rotations)].fill_(1)
        graph.replay()
        other.replay()
        known[i] = out[0, 0]
        observed[i] = ref[0, ::16]
        if m > 16:
            row_tiles[i] = ref[::16, ::16]
        vary[0] += (out != out[0, 0]).sum()
        vary[1] += (ref != ref[0:1]).sum()
        vary[2] += (ref[0].view(-1, 16) != observed[i, :, None]).sum()
        w[:, 16 * ((i - 1) % rotations)].zero_()
    inconsistent, mixed_rows, mixed_cols = vary.tolist()
    assert inconsistent == 0
    keys = known.cpu()
    table = {tuple(keys.roll(i, 0).tolist()): i for i in range(rotations)}
    assert len(table) == rotations
    starts = [table.get(tuple(v), -1) for v in observed.T.tolist()]
    period = next(d for d in range(1, len(starts) + 1) if starts[d:] == starts[:-d])
    rec = {
        "sid": sid,
        "m": m,
        "n": n,
        "k": k,
        "stride": w.stride(0),
        "hist": Counter(starts),
        "period": period,
        "starts": starts[:period],
        "mixed_rows": mixed_rows,
        "mixed_cols": mixed_cols,
        "raw": [],
        "rotated": [],
    }
    if m > 16 and mixed_rows:
        # Save all tile starts as diagnostics. The ordinary input check below
        # still rejects mixed-row signatures for the single-offset matcher.
        matrix = row_tiles.permute(1, 2, 0).cpu()
        rec["tile_starts"] = [
            [table.get(tuple(v), -1) for v in row.tolist()] for row in matrix
        ]
        assert rec["tile_starts"][0] == starts
    for _ in range(2):
        w.normal_()
        x.normal_()
        graph.replay()
        other.replay()
        rec["raw"].append(int((ref != out).sum()))
        if mixed_rows or mixed_cols or -1 in starts:
            continue
        staggered = torch.empty_like(out)
        # Rotate the complete input and one group of B rows per stagger.
        x0 = x.clone()
        w0 = w.contiguous()
        indices = torch.tensor(starts, device=x.device).repeat_interleave(16)
        for q in sorted(set(starts)):
            if q:
                x.copy_(x0.roll(-16 * q, 1))
                w.copy_(w0.roll(-16 * q, 1))
                other.replay()
            mask = indices == q
            staggered[:, mask] = out[:, mask]
        rec["rotated"].append(int((ref != staggered).sum()))
    return rec


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--ids", nargs="+", type=int, default=[109, 110, 119, 118, 115, 116, 114]
    )
    p.add_argument("--ms", nargs="+", type=int, default=[2, 3, 4, 5, 6, 7, 8, 16])
    a = p.parse_args()
    torch.manual_seed(718394)
    with (
        torch.inference_mode(),
        set_current_vllm_config(VllmConfig()),
        torch.cuda.stream(torch.cuda.Stream()),
        a.out.open("x") as handle,
    ):
        assert (
            torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx1151"
        )
        for sid in a.ids:
            w = layer(sid)
            for m in a.ms:
                if m <= 5 and w.nbytes <= 32 << 20:
                    continue
                r = trial(sid, m, w)
                print(json.dumps(r), file=handle, flush=True)
                print(
                    sid,
                    m,
                    r["period"],
                    r["starts"][:14],
                    r["mixed_rows"],
                    r["mixed_cols"],
                    r["raw"],
                    r["rotated"],
                    flush=True,
                )


if __name__ == "__main__":
    main()
