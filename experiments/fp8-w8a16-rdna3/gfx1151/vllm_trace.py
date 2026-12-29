"""Replay W8A16 projections with the exact inputs observed during generation."""

import random
import time
from statistics import median

import torch

import bench as b
from vllm_shapes import projection


def attach(model, expected):
    model.projection_calls = []
    model.trace_hooks = []

    def record(module, args):
        x = args[0]
        model.projection_calls.append(
            (module, x.detach().reshape(-1, x.shape[-1]).clone())
        )

    for module in model.modules():
        kernel = projection(module)
        if type(kernel).__name__ == "Rdna3FlydslW8A16Fp8LinearKernel":
            model.trace_hooks.append(module.register_forward_pre_hook(record))
    assert len(model.trace_hooks) == expected


def recheck(calls, outputs, truth, failed, select):
    """Recompute flagged dot products in FP64 from original packed bytes."""
    from verify_reductions import ReductionAudit

    audit = ReductionAudit(sum(output.numel() for output in outputs))
    for index, indices in failed:
        layer, x = calls[index]
        n, k = projection(layer).config.weight_shape
        data = layer.weight
        r = data.shape[2]
        res = outputs[index].flatten()
        refs = truth[id(x)].flatten()
        for part in indices.split(128):
            rows = part // n
            columns = part % n
            codes = data[columns // r, :, columns % r, :].reshape(-1, k)
            audit.add(
                index,
                rows,
                columns,
                x[rows],
                codes,
                layer.weight_scale.expand(n)[columns],
                refs[part],
                res[part],
                select(x.shape[0], n, k),
            )
    return audit.record()


def build(calls, control):
    """Unpack the exact loaded E4M3FN bytes into both control formats."""
    from flydsl_w8a16 import select_tile
    from vllm.model_executor.kernels.linear import TorchW8A16Fp8LinearKernel

    base = b.load(b.BASE, "baseline_trace") if control == "base" else None
    weights = {}
    truth = {}
    shapes = []
    ideal = 0
    for layer, x in calls:
        kernel = projection(layer)
        n, k = kernel.config.weight_shape
        m = x.shape[0]
        shapes.append((m, n, k))
        s = layer.weight_scale
        assert s.numel() in (1, n) and x.shape[1] == k
        ideal += b.roof(m, n, k, s.numel())
        if layer not in weights:
            # The tuned panel order is [N/r,K/d,r,d].
            raw = layer.weight.transpose(1, 2).contiguous().reshape(n, k)
            if control == "base":
                weights[layer] = base.prepare_once(raw)
            else:
                ctrl = TorchW8A16Fp8LinearKernel(
                    kernel.config, kernel.layer_param_names
                )
                obj = torch.nn.Module()
                obj.processed_weight_dims = (0, 1)
                obj.weight = torch.nn.Parameter(
                    raw.view(torch.float8_e4m3fn).T, requires_grad=False
                )
                obj.weight_scale = torch.nn.Parameter(
                    s.expand(n).clone(), requires_grad=False
                )
                ctrl.process_weights_after_loading(obj)
                weights[layer] = (ctrl, obj)
            # Check one whole layer at a time to bound peak memory on the APU.
            xs = [inp for mod, inp in calls if mod is layer]
            a = torch.cat(xs)
            y = (a.float() @ raw.view(torch.float8_e4m3fn).float().T) * s
            truth.update(
                zip(map(id, xs), y.split([inp.shape[0] for inp in xs]), strict=True)
            )
            del raw, a, y
    assert len(weights) == len({mod for mod, _ in calls})
    torch.cuda.empty_cache()

    def run(tag, layer, x):
        if tag == "base":
            return base.matmul_fp8(x, weights[layer], layer.weight_scale)
        if tag == "torch":
            ctrl, obj = weights[layer]
            return ctrl.apply_weights(obj, x)
        return projection(layer).apply_weights(layer, x)

    graphs = {}
    outputs = {}
    for tag in (control, "tuned"):

        def replay(tag=tag):
            return [run(tag, layer, x) for layer, x in calls]

        replay()
        g = torch.cuda.CUDAGraph()
        g.capture_begin()
        outputs[tag] = replay()
        g.capture_end()
        graphs[tag] = g
    errors = {}
    for tag, g in graphs.items():
        g.replay()
        # Keeping all the FP32 differences at once would exceed the available
        # memory on large checkpoints. Reduce the squared norms in batches.
        sums = torch.zeros(2, device="cuda", dtype=torch.float64)
        worst = torch.zeros((), device="cuda")
        failed = []
        for i in range(0, len(calls), 32):
            ref = torch.cat([truth[id(x)].flatten() for _, x in calls[i : i + 32]])
            values = torch.cat([v.flatten() for v in outputs[tag][i : i + 32]]).float()
            error = (values - ref).abs()
            sums += torch.stack([error.square().sum(), ref.square().sum()])
            ratios = error / (0.004 * ref.abs() + 0.0001)
            worst = torch.maximum(worst, ratios.amax())
            if tag != "torch":
                positions = torch.nonzero(ratios > 1).flatten()
                if positions.numel():
                    for j, out in enumerate(outputs[tag][i : i + 32]):
                        idx = positions[positions < out.numel()]
                        if idx.numel():
                            failed.append((i + j, idx))
                        positions = positions[positions >= out.numel()] - out.numel()
                    assert not positions.numel()
        errors[tag] = {
            "relative_l2": (sums[0] / sums[1]).sqrt().item(),
            "max_normalized": worst.item(),
        }
        assert errors[tag]["relative_l2"] < 0.01
        if tag != "torch":
            select = base._select_tile if tag == "base" else select_tile
            errors[tag].update(recheck(calls, outputs[tag], truth, failed, select))
            print(tag, errors[tag], flush=True)
            assert errors[tag]["matched"] == errors[tag]["flagged"], errors[tag]
    # The graphs contain raw device addresses. Retain every source and
    # destination through the final replay, including the control weights.
    return graphs, outputs, weights, ideal, errors, shapes


def measure_pair(calls, seconds, control):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    with torch.cuda.stream(torch.cuda.Stream()):
        graphs, outputs, weights, ideal, errors, shapes = build(calls, control)
        print(
            f"Captured {len(calls)} projections, ideal {ideal / 1000:.2f} ms",
            flush=True,
        )
        for g in graphs.values():
            g.replay()
        torch.cuda.synchronize()
        t0, t1 = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        times = {k: [] for k in graphs}
        sensors = []
        rng = random.Random(4172)
        order = list(graphs)
        started = time.monotonic()
        while time.monotonic() - started < seconds:
            if len(sensors) % 2 == 0:
                rng.shuffle(order)
            else:
                order.reverse()
            for tag in order:
                t0.record()
                graphs[tag].replay()
                t1.record()
                t1.synchronize()
                times[tag].append(t0.elapsed_time(t1))
            sensors.append(b.sensors())
        elapsed = time.monotonic() - started
        med = {tag: median(ts) for tag, ts in times.items()}
        assert len(outputs["tuned"]) == len(shapes)
        print(
            f"Replayed {len(sensors)} pairs against {control} in {elapsed:.1f} s",
            med,
            errors,
            flush=True,
        )
        return {
            "layers": len(weights),
            "elapsed_s": elapsed,
            "shapes": shapes,
            "roof_ms": ideal / 1000,
            "median_ms": med,
            "samples_ms": times,
            "telemetry": sensors,
            "errors": errors,
        }


@torch.inference_mode()
def measure(model, seconds):
    for h in model.trace_hooks:
        h.remove()
    del model.trace_hooks
    calls = model.projection_calls
    del model.projection_calls
    # Only two formats need to fit at once. The largest checkpoints cannot
    # keep the expanded Torch and both FP8 weights resident simultaneously.
    return {name: measure_pair(calls, seconds, name) for name in ("base", "torch")}
