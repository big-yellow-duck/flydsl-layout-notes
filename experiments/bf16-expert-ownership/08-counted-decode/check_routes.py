"""Check live job ownership and changed graph inputs independently of performance."""

import argparse
import json

import numpy as np
import torch
from compare import bench, implementations


def check_list(module, uid, storage, experts):
    """Check the exact worklist without relying on the order of atomic increments."""
    flat = uid.numpy().ravel()
    valid = np.flatnonzero((flat >= 0) & (flat < experts))
    capacity = module["_rows"](*uid.shape)
    offset = 0
    jobs = []
    for e, count in enumerate(np.bincount(flat[valid], minlength=experts)):
        for i in range(0, count, capacity):
            jobs.append((e, offset + i, min(capacity, count - i)))
        offset += count
    n = storage["tile_count"].item()
    assert n == len(jobs) <= len(storage["tiles"])
    np.testing.assert_array_equal(
        storage["tiles"][:n].cpu().numpy(), np.asarray(jobs).reshape(-1, 3)
    )
    order = storage["sorted_ids"][:offset].cpu().numpy()
    np.testing.assert_array_equal(np.sort(order), valid)
    np.testing.assert_array_equal(flat[order], np.sort(flat[valid]))
    return int(n)


def changes(tokens, experts, k, generator):
    size = (tokens, k)
    n = tokens * k
    flat = torch.arange(n, dtype=torch.int32)
    if experts == 256 and tokens == 64:
        for active in (
            140,
            141,
            99,
            100,
            101,
            180,
            181,
            179,
            144,
            150,
            172,
            200,
            256,
            139,
        ):
            yield f"tiles-{active}", (flat % active).view(size)
    for hot in (0, 1, 8, 9, 15, 16, 17, 32, 33, n):
        if hot > n:
            continue
        # Poison the inactive slots with both low and high invalid IDs.
        ids = torch.full((n,), -1, dtype=torch.int32)
        ids[1::2] = experts
        ids[:hot] = experts - 1
        yield f"hot-{hot}", ids[torch.randperm(n, generator=generator)].view(size)
    yield (
        "mixed",
        torch.randint(-2, experts + 2, size, generator=generator, dtype=torch.int32),
    )
    yield "empty-after-mixed", torch.full(size, -1, dtype=torch.int32)
    yield "balanced-after-empty", (flat % experts).view(size)


def check_graph(module, shape, limit, stream, generator):
    t, h, e, _i, k = shape
    x, w1, w2, probs, ids = [v.cuda() for v in module["make_inputs"](*shape)]
    out = torch.empty_like(x)
    ws = {
        name: torch.empty(dims, device="cuda", dtype=dt)
        for name, dims, dt in module["_workspace_spec"](shape)
    }

    def launch():
        return module["moe_bf16"](
            x, w1, w2, probs, ids, workers=limit, workspace=ws, out=out
        )

    assert launch() is out
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        assert launch() is out
    tests = []

    def replay(tag, source, rng):
        ids.copy_(source)
        probs.copy_(torch.randn(t, k, generator=rng).softmax(1))
        x.copy_(torch.randn(t, h, generator=rng).bfloat16())
        expected = bench.BENCH["fixed_route_reference"](x, w1, w2, probs, ids)
        for buffer in ws.values():
            buffer.fill_(float("nan") if buffer.is_floating_point() else -7)
        out.fill_(float("nan"))
        graph.replay()
        error = bench.check(out, expected)
        allowed = 0.008 + 0.018 * expected.float().abs()
        max_fraction = ((out.float() - expected.float()).abs() / allowed).max().item()
        assert max_fraction <= 1
        n = None
        if "tiles" in ws:
            n = check_list(module, source, ws, e)
            if tag.startswith("tiles-"):
                assert n == int(tag[6:])
        first = out.clone()
        graph.replay()
        assert torch.equal(first, out)
        tests.append(
            {
                "input": tag,
                "live": n,
                "max_error": error,
                "max_tolerance_fraction": max_fraction,
            }
        )

    for tag, source in changes(t, e, k, generator):
        replay(tag, source, generator)
    if t == 64 and e == 256:
        # Keep the original fixtures reproducible as we add boundary cases.
        extra = torch.Generator().manual_seed(184)
        flat = torch.arange(t * k, dtype=torch.int32)
        for live in (183, 184, 185):
            replay(f"tiles-{live}", (flat % live).view(t, k), extra)
    return {"shape": shape, "workers": limit, "tests": tests}


@torch.inference_mode()
def run(label):
    variants, sources = implementations([label])
    module, _ = variants[label]
    gen = torch.Generator().manual_seed(283)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        series = [
            check_graph(module, shape, cap, stream, gen)
            for shape, cap in [
                ((64, 2048, 256, 512, 8), 320),
                ((64, 64, 256, 64, 8), 7),
                ((128, 64, 256, 64, 8), 320),
                ((17, 31, 59, 37, 3), 3),
                ((16, 64, 256, 64, 8), 320),
                ((1, 64, 33, 64, 8), 1),
                ((337, 128, 16, 64, 4), 320),
                ((337, 128, 17, 64, 4), 3),
                ((257, 64, 257, 64, 5), 4),
            ]
        ]
    return {
        "sources": sources,
        "replayed_inputs": sum(len(s["tests"]) for s in series),
        "series": series,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", default="solution")
    print(json.dumps(run(p.parse_args().variant), indent=2))
