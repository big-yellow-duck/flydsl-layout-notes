"""Find the K16 starting block of each native 16x16 output tile.

Confirm the proposed order on all entries of the same shape for ordinary
inputs. This probe leaves the actual weight cache untouched.
"""

import argparse
import json
from pathlib import Path

import torch
from vllm.config import VllmConfig, set_current_vllm_config

import wmma_order
from common import dispatch, layer
from probe import capture

from .grid import SIZES


def probe(sid, m, w):
    n, k = w.shape
    assert (n, k, w.stride(0)) == SIZES[sid] and n % 16 == 0
    x = w.new_ones((m, k))
    native = dispatch("vllm")
    direct = wmma_order.ascending()
    base, ref = capture(lambda: native(x, w))
    other, trial = capture(lambda: direct(x, w))
    signature, anchor = wmma_order.calibrate(k, x.device)
    count = k // 16
    w.zero_()
    probes = w.new_empty((count, (m + 15) // 16, n // 16))
    inconsistent = torch.zeros((), dtype=torch.int64, device=x.device)
    # Check all positions, including a possible partial last row tile.
    for j in range(count):
        w[:, 16 * j].fill_(2**30)
        w[:, 16 * ((j + 1) % count)].fill_(-(2**30))
        w[:, 16 * ((j - 1) % count)].fill_(1)
        base.replay()
        probes[j] = ref[::16, ::16]
        full = m // 16
        if full:
            inconsistent += torch.count_nonzero(
                ref[: 16 * full].reshape(full, 16, n // 16, 16)
                != probes[j, :full, None, :, None]
            )
        if m % 16:
            inconsistent += torch.count_nonzero(
                ref[16 * full :].reshape(-1, n // 16, 16) != probes[j, -1, :, None]
            )
        w[:, 16 * ((j - 1) % count)].zero_()
    tiles, _, invalid = wmma_order.rotations(probes, signature, anchor)
    mixed = int(inconsistent)
    starts = tiles.cpu().tolist()
    raw = []
    aligned = []
    for _ in range(2):
        x.normal_()
        w.normal_()
        base.replay()
        other.replay()
        raw.append(int((trial.view(torch.int16) != ref.view(torch.int16)).sum()))
        if mixed or invalid:
            continue
        corrected = torch.empty_like(ref)
        keep_x, keep_w = x.clone(), w.clone()
        blocks = tiles.repeat_interleave(16, 0)[:m].repeat_interleave(16, 1)
        for offset in torch.unique(tiles).tolist():
            x.copy_(keep_x.roll(-16 * offset, 1))
            w.copy_(keep_w.roll(-16 * offset, 1))
            other.replay()
            mask = blocks == offset
            corrected[mask] = trial[mask]
        aligned.append(
            int((corrected.view(torch.int16) != ref.view(torch.int16)).sum())
        )
    return {
        "sid": sid,
        "m": m,
        "n": n,
        "k": k,
        "stride": w.stride(0),
        "tile_starts": starts,
        "raw": raw,
        "rotated": aligned,
        "mixed": mixed,
        "invalid": invalid,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--ids", type=int, nargs="+", default=[120, 24, 117, 112, 154, 155])
    p.add_argument(
        "--ms", type=int, nargs="+", default=[24, 32, 40, 48, 56, 64, 128, 256, 512]
    )
    args = p.parse_args()
    assert (
        torch.cuda.get_device_properties(0).gcnArchName.partition(":")[0] == "gfx1151"
    )
    torch.set_num_threads(2)
    torch.manual_seed(114935)
    with (
        torch.inference_mode(),
        set_current_vllm_config(VllmConfig()),
        torch.cuda.stream(torch.cuda.Stream()),
        args.out.open("x") as f,
    ):
        for sid in args.ids:
            weight = layer(sid)
            for m in args.ms:
                row = probe(sid, m, weight)
                print(json.dumps(row), file=f, flush=True)
                print(
                    sid,
                    m,
                    row["invalid"],
                    row["mixed"],
                    row["tile_starts"][0][:7],
                    row["rotated"],
                    flush=True,
                )
            del weight
