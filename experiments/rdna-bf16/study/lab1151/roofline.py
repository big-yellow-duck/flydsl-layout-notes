"""Empirical read-only, copy and compute ceilings without profiler instrumentation."""

import json, sys, torch, random
import numpy as np
from statistics import median
import flydsl.compiler as flyc
import flydsl.expr as fx
from probe import capture
from tune import sample


@flyc.kernel
def _read(
    a: fx.Tensor, out: fx.Tensor, U: fx.Constexpr, W: fx.Constexpr, CACHE: fx.Constexpr
):
    t = fx.thread_idx.x
    b = fx.block_idx.x
    av = fx.rocdl.make_buffer_tensor(a, max_size=False)
    bv = fx.rocdl.make_buffer_tensor(out, max_size=False)
    vec = fx.make_rmem_tensor(8, fx.BFloat16)
    accum = fx.Int32(0)
    load = fx.make_copy_atom(fx.rocdl.BufferCopy128b(CACHE), fx.BFloat16)
    for step in fx.range_constexpr(U):
        row = (b * U + step) * (W * 32) + t
        fx.copy(load, fx.slice(av, (row, None)), vec)
        words = vec.load().bitcast(fx.Int32)
        for i in fx.range_constexpr(4):
            accum = accum ^ words[i]
    for bit in fx.range_constexpr(5):
        accum = accum ^ fx.Int32(fx.gpu.shuffle_xor(accum, 1 << bit, 32))
    if t % 32 == 0:
        value = fx.make_rmem_tensor(1, fx.Int32)
        value[0] = accum
        store = fx.make_copy_atom(fx.rocdl.BufferCopy32b(0), fx.Int32)
        fx.copy(store, value, fx.slice(bv, (b * W + t // 32, None)))


@flyc.jit
def _launch(
    a: fx.Tensor,
    out: fx.Tensor,
    U: fx.Constexpr,
    W: fx.Constexpr,
    CACHE: fx.Constexpr,
    GRID: fx.Constexpr,
    stream: fx.Stream,
):
    _read(a, out, U, W, CACHE).launch(
        grid=(GRID, 1, 1), block=(W * 32, 1, 1), stream=stream
    )


def build(a, u, w, cache):
    grid = len(a) // (w * 32 * u)
    y = torch.empty((grid * w, 1), device=a.device, dtype=torch.int32)
    ts = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in (a, y)]
    stream = fx.Stream(torch.cuda.current_stream())
    op = flyc.compile(_launch, *ts, u, w, cache, grid, stream)

    def run():
        op(a, y, u, w, cache, grid, fx.Stream(torch.cuda.current_stream()))
        return y

    g, y = capture(run)
    x = a.view(torch.int32).view(grid, u, w, 32, 4)
    for j in (0, grid // 2, grid - 1):
        ref = np.bitwise_xor.reduce(x[j].cpu().numpy(), axis=(0, 2, 3))
        assert np.array_equal(ref, y[j * w : j * w + w, 0].cpu().numpy()), (
            j,
            ref,
            y[j * w : j * w + w],
        )
    return g, y


@torch.inference_mode()
def run(path):
    torch.manual_seed(99711)
    props = torch.cuda.get_device_properties(0)
    a = torch.randn(2**26, 8, device="cuda", dtype=torch.bfloat16)
    jobs = {}
    with open(path, "w") as f:

        def record(key, times, bw=None, ops=None):
            med = median(times)
            print(
                json.dumps(
                    dict(
                        device=str(props),
                        key=key,
                        times=times,
                        gbs=bw / med / 1e3 if bw else None,
                        tflops=ops / med / 1e6 if ops else None,
                    )
                ),
                file=f,
                flush=True,
            )
            print(
                key, round(med, 2), round((bw or ops) / med / (1e3 if bw else 1e6), 2)
            )

        for u in (4, 8, 16):
            for waves in (1, 4, 8):
                for cache in (0, 3, 6):
                    jobs[u, waves, cache] = build(a, u, waves, cache)
        gcopy, ycopy = capture(lambda: a.clone())
        keys = list(jobs)
        times = {k: [] for k in keys}
        ctimes = []
        randomizer = random.Random(12017)
        for i in range(29):
            randomizer.shuffle(keys)
            for key in keys:
                t = sample(jobs[key][0], 3)
                if i >= 4:
                    times[key].append(t)
            t = sample(gcopy, 3)
            if i >= 4:
                ctimes.append(t)
        for key, t in times.items():
            record(key, t, bw=a.numel() * 2)
        record("copy", ctimes, bw=a.numel() * 4)
        del jobs, gcopy, ycopy, a
        for n in (2048, 3072, 4096, 6144, 8192):
            x = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
            w = torch.randn_like(x)
            g, y = capture(lambda: x @ w.T)
            record(
                "square" + str(n), [sample(g, 2) for _ in range(28)][3:], ops=2 * n**3
            )
            del g, y, x, w


if __name__ == "__main__":
    run(sys.argv[1])
