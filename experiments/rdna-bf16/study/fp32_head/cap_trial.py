"""Compare the ordinary FP32 store and the fused soft-cap store in isolation."""

import argparse, json, statistics
from pathlib import Path
import torch
from .ops import resolve
from .softcap import resolve as fused
from .bench import sample
from .search import SIZES


@torch.inference_mode()
def run(plan, ids, ms):
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    table = json.loads(plan.read_text())
    torch.manual_seed(733117)
    for sid in ids:
        n, k = SIZES[sid]
        w = torch.empty(n, k, device="cuda", dtype=torch.bfloat16).normal_(std=k**-0.5)
        for m in ms:
            key = f"{arch}/{m}/{n}/{k}/{k}"
            cfg = table.get(key)
            if not cfg or cfg["kernel"] != "head_wmma":
                continue
            f, plain = resolve(cfg)
            g, capped = fused(dict(cfg, kernel="capped_wmma"))
            x = torch.randn(m, k, device=w.device, dtype=w.dtype)

            def control():
                return f(x, w, plain).div_(30.0).tanh_().mul_(30.0)

            def opt():
                return g(x, w, capped)

            errors = []
            for scale in (0.01, 1.0, 30.0, 300.0):
                x.normal_(std=scale)
                a = control()
                b = opt()
                err = float((a - b).norm() / a.norm())
                mx = float((a - b).abs().max())
                assert b.dtype == torch.float32 and err < 2e-5 and mx < 1e-4, (
                    key,
                    err,
                    mx,
                )
                errors.append((err, mx))
                del a, b
            x.normal_()
            times = [[], []]
            for i in range(14):
                for j in (0, 1) if i % 2 else (1, 0):
                    t = sample((control, opt)[j])
                    if i >= 2:
                        times[j].append(t)
            t0, t1 = map(statistics.median, times)
            print(
                key,
                round(t0, 2),
                round(t1, 2),
                round(100 * (1 - t1 / t0), 2),
                max(x[0] for x in errors),
                max(x[1] for x in errors),
                flush=True,
            )
        del w


def ints(value):
    return [int(j) for j in value.split(",")]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("plan", type=Path)
    p.add_argument("--ids", type=ints, default=[128, 143])
    p.add_argument("--ms", type=ints, default=[8, 16, 32, 64, 128, 256, 512])
    a = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(a.plan, a.ids, a.ms)
