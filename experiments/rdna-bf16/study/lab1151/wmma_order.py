"""Compare the cyclic K order of HIP graph BF16 matmuls on known vectors.

Measure the cancellation signature of a single-wave ascending WMMA graph on
the current GPU. Demand a unique rotation of the *entire* signature for each
output. Then test those offsets on fresh ordinary BF16 inputs.
"""

import argparse
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import torch
from vllm.config import VllmConfig, set_current_vllm_config

from common import dispatch, layer
from probe import capture

RUNS = Path(__file__).resolve().parent / "runs"


def ascending():
    return dispatch(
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


def probe(x, w, graph, output):
    count = x.shape[1] // 16
    assert count >= 3 and x.shape[1] % 16 == 0
    w.zero_()
    x.fill_(1.0)
    observations = []
    for i in range(count):
        w[:, i * 16].fill_(2**30)
        w[:, ((i + 1) % count) * 16].fill_(-(2**30))
        w[:, ((i - 1) % count) * 16].fill_(1)
        graph.replay()
        observations.append(output.clone())
        w[:, ((i - 1) % count) * 16].zero_()
    return torch.stack(observations)


@lru_cache(maxsize=32)
def calibrate(k, device):
    x = torch.ones((8, k), device=device, dtype=torch.bfloat16)
    w = torch.ones((16, k), device=device, dtype=x.dtype)
    fn = ascending()
    graph, out = capture(lambda: fn(x, w))
    measured = probe(x, w, graph, out)
    signature = measured[:, 0, 0].contiguous()
    assert torch.equal(measured, signature[:, None, None].expand_as(measured))
    values = signature.tolist()
    hist = Counter(values)
    anchor = next((i for i, v in enumerate(values) if hist[v] == 1), None)
    if anchor is None:
        raise ValueError(f"Ambiguous WMMA reference for K={k}: {hist}")
    return signature, anchor


def rotations(stack, signature, anchor):
    # Use the sole occurrence of this value to propose a shift. Comparing
    # all K16 positions rejects split or permuted reductions that share it.
    count = len(signature)
    assert stack.shape[0] == count and 0 <= anchor < count
    observed = stack == signature[anchor]
    hits = observed.sum(0, dtype=torch.int32)
    candidate = (observed.byte().argmax(0).int() - anchor) % count
    good = hits == 1
    for start in range(0, count, 16):
        steps = torch.arange(
            start, min(start + 16, count), device=stack.device, dtype=torch.int32
        )
        expected = signature[(steps[:, None, None] - candidate[None]) % count]
        good &= (stack[start : start + len(steps)] == expected).all(0)
    picked = torch.where(good, candidate, -1)
    return picked, hits, int((~good).sum())


def detect(x, w, g, y):
    m, k = x.shape
    signature, anchor = calibrate(k, x.device)
    values = probe(x, w, g, y)
    picked, hits, invalid = rotations(values, signature, anchor)

    def encode(a):
        return {str(j): n for j, n in Counter(a.flatten().tolist()).most_common()}

    blocks = picked.reshape(m, -1, 16)
    starts = blocks[:, :, 0]
    period = next(
        (
            d
            for d in range(1, min(128, starts.shape[1] - 1) + 1)
            if torch.equal(starts[:, d:], starts[:, :-d])
        ),
        starts.shape[1],
    )
    sample = starts[0, : min(period, 128)].cpu().tolist()
    return (
        {
            "invalid": invalid,
            "signature": signature.tolist(),
            "anchor": anchor,
            "count": encode(hits),
            "hist": encode(picked),
            "period": period,
            "sample": sample,
            "mixed": int((blocks != starts[..., None]).any(-1).sum()),
            "row_delta": int((starts != starts[:1]).sum()),
        },
        picked,
        hits,
    )


def trial(sid, m, w):
    n, k = w.shape
    x = torch.randn(m, k, device="cuda", dtype=w.dtype)
    stock = dispatch("vllm")
    test = ascending()
    base, ref = capture(lambda: stock(x, w))
    cand, out = capture(lambda: test(x, w))
    result, picked, hits = detect(x, w, base, ref)
    other, _, _ = detect(x, w, cand, out)
    result.update(id=sid, m=m, n=n, k=k, stride=w.stride(0), fly=other)
    aligned = (
        not (result["invalid"] or result["mixed"] or result["row_delta"])
        and bool((hits == 1).all())
        and other["hist"] == {"0": n * m}
    )
    x.normal_()
    w.normal_()
    base.replay()
    cand.replay()
    result["raw_diff"] = int((out.view(torch.int16) != ref.view(torch.int16)).sum())
    if aligned:
        # Rotate each B row's K16s in groups of columns and make the same
        # rotation of A for that group. Independent of launch configuration.
        y = torch.empty_like(out)
        for v in torch.unique(picked[0]).tolist():
            if v:
                x.copy_(x.roll(-16 * v, 1))
                w.copy_(w.roll(-16 * v, 1))
            cand.replay()
            mask = picked[0] == v
            y[:, mask] = out[:, mask]
            if v:
                x.copy_(x.roll(16 * v, 1))
                w.copy_(w.roll(16 * v, 1))
        result["matched_diff"] = int(
            (y.view(torch.int16) != ref.view(torch.int16)).sum()
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument(
        "--ids",
        nargs="+",
        type=int,
        default=[109, 110, 115, 116, 24, 117, 112, 111, 155],
    )
    p.add_argument("--ms", nargs="+", type=int, default=[2, 4, 6, 8, 16])
    p.add_argument(
        "--shared-shards",
        action="store_true",
        help="Include the two rank-local shared expert GEMMs from an evenly split checkpoint.",
    )
    args = p.parse_args()
    torch.manual_seed(834961)
    torch.set_num_threads(2)
    with (
        torch.inference_mode(),
        set_current_vllm_config(VllmConfig()),
        torch.cuda.stream(torch.cuda.Stream()),
        (RUNS / (args.tag + ".jsonl")).open("x") as handle,
    ):
        extra = ["gate_up_tp2", "down_tp2"] if args.shared_shards else []
        for sid in [*args.ids, *extra]:
            if sid in extra:
                n, k, pitch = (
                    (512, 2048, 2112) if sid == "gate_up_tp2" else (2048, 256, 256)
                )
                w = torch.randn((n, pitch), device="cuda", dtype=torch.bfloat16)[:, :k]
            else:
                w = layer(sid)
            for m in args.ms:
                if m <= 5 and w.nbytes <= 32 << 20:
                    continue
                r = trial(sid, m, w)
                print(json.dumps(r, allow_nan=False), file=handle, flush=True)
                print(
                    sid,
                    m,
                    r["period"],
                    r["sample"][:14],
                    r["mixed"],
                    r["row_delta"],
                    r["raw_diff"],
                    r.get("matched_diff"),
                    flush=True,
                )
            del w


if __name__ == "__main__":
    main()
