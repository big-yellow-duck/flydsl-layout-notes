"""Check bounds, real Qwen4 operands, scaled BF16 values, and change after capture."""

import torch, json, argparse
from torch.utils._python_dispatch import TorchDispatchMode
from safetensors.torch import load_file
from common import ROOT, RUNS, dispatch, shape, SHAPES
from vllm.config import VllmConfig, set_current_vllm_config
from probe import capture


class Guard(TorchDispatchMode):
    """Substitute one aligned contiguous output with a guarded storage view."""

    def __init__(self, m, n):
        super().__init__()
        self.backing = torch.full(
            (m * n + 512,), -47.75, dtype=torch.bfloat16, device="cuda"
        )
        self.result = self.backing[256:-256].view(m, n)
        self.found = False

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if (
            func == torch.ops.aten.empty.memory_format
            and kwargs.get("dtype") == torch.bfloat16
            and tuple(args[0]) == self.result.shape
            and not self.found
        ):
            self.found = True
            return self.result
        return func(*args, **kwargs)

    def verify(self, y):
        assert self.found and self.result.data_ptr() == y.data_ptr()
        assert (self.backing[:256] == -47.75).all() and (
            self.backing[-256:] == -47.75
        ).all()


def metrics(x, w, y, base, head):
    # Full accumulation reference in bounded chunks, including both output tails.
    total = count = changed = argmax_diff = top5diff = 0
    ss = torch.zeros(5, device="cuda", dtype=torch.float64)
    mx = torch.zeros(3, device="cuda")
    for j in range(0, len(x), max(1, min(512, (16 << 20) // len(w)))):
        size = max(1, min(512, (16 << 20) // len(w)))
        ref = x[j : j + size].float() @ w.float().T
        old = base[j : j + size].float()
        new = y[j : j + size].float()
        ideal = ref.bfloat16().float()
        total += ref.numel()
        count += int((old != new).sum())
        changed += int((ideal != new).sum())
        a = ref - new
        b = ref - old
        c = old - new
        ss += torch.stack([v.square().sum() for v in (ref, a, b, c, ref - ideal)])
        mx = torch.maximum(mx, torch.stack([v.abs().max() for v in (a, b, c)]))
        if head:
            argmax_diff += int((old.argmax(1) != new.argmax(1)).sum())
            top5diff += int(
                (
                    old.topk(5, dim=1).indices.sort().values
                    != new.topk(5, dim=1).indices.sort().values
                )
                .any(dim=1)
                .sum()
            )
    error, prior, diff, best = (ss[1:] / ss[0]).sqrt().tolist()
    assert error < 0.003 and diff < 0.006 and torch.isfinite(mx).all(), (
        error,
        prior,
        diff,
        best,
    )
    return dict(
        count=total,
        vs_baseline_mismatch=count,
        vs_rounded_mismatch=changed,
        rel_l2_fp32=error,
        base_l2_fp32=prior,
        vs_baseline_l2=diff,
        rounded_l2=best,
        max_errors=mx.tolist(),
        argmax_diff=argmax_diff if head else None,
        top5_diff=top5diff if head else None,
    )


def check(args):
    table = json.loads((ROOT / args.table).read_text())
    root = RUNS / "captured"
    inputs = load_file(str(root / "inputs.safetensors"))
    cases = {shape(i): i for i in range(len(SHAPES))}
    f = RUNS / (args.tag + ".jsonl")
    done = set()
    if f.exists():
        done = {
            (r["key"], json.dumps(r["spec"], sort_keys=True))
            for r in map(json.loads, f.read_text().splitlines())
        }
    with f.open("a") as out:
        for key, t in table.items():
            if not key.startswith("gfx1151/"):
                continue
            m, n, k, stride = map(int, key.split("/")[1:])
            sid = cases[n, k]
            if args.ids and sid not in args.ids:
                continue
            sig = f"{n}-{k}-{stride}"
            capture_path = root / (sig + ".safetensors")
            if args.actual and not capture_path.exists():
                continue
            if args.ms and m not in args.ms:
                continue
            configs = t if isinstance(t, list) else [t]
            for cfg in configs:
                if (key, json.dumps(cfg, sort_keys=True)) in done:
                    continue
                torch.manual_seed(312803 + m + sid * 1000)
                head = SHAPES[sid]["kind"] == "head"
                x = torch.empty(m, k, device="cuda", dtype=torch.bfloat16)
                w = torch.full(
                    (n, stride), float("nan"), device=x.device, dtype=x.dtype
                )[:, :k]
                op = dispatch(cfg)
                x.normal_()
                w.normal_()
                guard = Guard(m, n)

                def guarded():
                    guard.found = False
                    with guard:
                        return op(x, w)

                g, y = capture(guarded)
                guard.verify(y)
                results = {}
                tests = ["scaled", "random"]
                captured = inputs.get(f"{m}-{sig}")
                if captured is not None and capture_path.exists():
                    tests.append("model")
                for name in tests:
                    if name == "model":
                        x.copy_(captured)
                        w.copy_(load_file(str(capture_path))["weight"])
                    else:
                        w.normal_(0, 0.03125 if name == "scaled" else 1.0)
                        x.normal_(0, 4.0 if name == "scaled" else 1.0)
                    y.fill_(float("nan"))
                    g.replay()
                    guard.verify(y)
                    base = dispatch(args.control)(x, w)
                    results[name] = metrics(x, w, y, base, head)
                    del base
                print(
                    json.dumps(
                        dict(
                            key=key,
                            id=sid,
                            control=args.control,
                            spec=cfg,
                            results=results,
                        ),
                        allow_nan=False,
                    ),
                    file=out,
                    flush=True,
                )
                print(
                    sid,
                    key,
                    cfg["kernel"],
                    list(results),
                    max(q["rel_l2_fp32"] for q in results.values()),
                )
                del x, w, g, y, guard


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("table")
    p.add_argument("tag")
    p.add_argument("--control", default="vllm", choices=["vllm", "torch", "mm"])
    p.add_argument("--ids", type=lambda v: list(map(int, v.split(","))))
    p.add_argument("--ms", type=lambda v: list(map(int, v.split(","))))
    p.add_argument("--actual", action="store_true")
    torch.set_float32_matmul_precision("highest")
    with torch.inference_mode(), set_current_vllm_config(VllmConfig()):
        check(p.parse_args())
