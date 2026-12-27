"""Inspect the fixed 16K skew fixture without relaxing the comparison threshold.

The usual harness aborts at the first numerical miss. Here we compare all
captured outputs with Triton and recompute the affected slots in FP64 on CPU.
This diagnostic collects no timings.
"""

import contextlib
import json
import runpy
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from vllm.model_executor.layers.fused_moe import fused_moe

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "tools"))
import compare_expert_ownership as bench

P03 = bench.PREFILL / "03-reuse-rows/solution.py"
REPEAT = HERE / "solution.py"
P04 = bench.PREFILL / "04-sorted-weights/solution.py"
P05 = bench.PREFILL / "05-valid-routes/solution.py"


def report(t, u):
    err = (t.float() - u.float()).abs()
    wrong = err > (0.008 + 0.018 * u.float().abs())
    return {
        "nan": int(t.isnan().sum()),
        "difference": int((err != 0).sum()),
        "outside": int(wrong.sum()),
        "max_abs_error": err.max().item(),
        "first_bad": wrong.nonzero()[:3].tolist(),
    }


def slot_reference(cpu, out_row, col):
    """Keep the original expert batch in FP32 and check one token in FP64."""
    x, w1, w2, scales, ids = cpu
    acts = []
    values = []
    ideal = []
    diagnostic = []
    for slot in range(ids.shape[1]):
        expert = ids[out_row, slot].item()
        tok, sl = torch.where(ids == expert)
        idx = ((tok == out_row) & (sl == slot)).nonzero()[0, 0].item()
        g = F.linear(x[tok].float(), w1[expert].float())
        gate, up = g.bfloat16().float().chunk(2, dim=-1)
        a = (F.silu(gate).bfloat16().float() * up).bfloat16()
        acts.append(a[idx])
        y = F.linear(a.float(), w2[expert].float())
        values.append((y[idx, col] * scales[out_row, slot]).bfloat16())
        exact = F.linear(x[out_row].double(), w1[expert].double())
        ideg, ideu = exact.bfloat16().double().chunk(2, dim=-1)
        ida = (F.silu(ideg).bfloat16().double() * ideu).bfloat16()
        dy = F.linear(ida.double(), w2[expert, col : col + 1].double())[0]
        ideal.append((dy * scales[out_row, slot].double()).bfloat16())
        diff = (ida != a[idx]).nonzero().flatten().tolist()
        diag = {
            "expert": expert,
            "slot": slot,
            "scale": scales[out_row, slot].item(),
            "index": idx,
            "expert_rows": len(tok),
            "torch_dot": y[idx, col].item(),
            "f64_dot": dy.item(),
            "fp64_activation_diffs": diff[:8],
        }
        if diff:
            diag["coordinates"] = [
                {
                    "column": j,
                    "torch_gate": g[idx, j].item(),
                    "exact_gate": exact[j].item(),
                    "torch_up": g[idx, j + 512].item(),
                    "exact_up": exact[j + 512].item(),
                    "torch_act": a[idx, j].item(),
                    "f64_act": ida[j].item(),
                }
                for j in diff[:5]
            ]
        diagnostic.append(diag)
    return torch.stack(acts), torch.stack(values), torch.stack(ideal), diagnostic


def run(label, row, col):
    shape, cpu = bench.inputs(label)
    expected = bench.BENCH["fixed_route_reference"](*cpu)
    gpu = [z.cuda() for z in cpu]
    top_k = shape[-1]
    r = {
        "case": label,
        "shape": shape,
        "index": [row, col],
        "torch_value": expected[row, col].item(),
        "graphs": {},
    }
    outputs = {}
    for p in (P03, REPEAT, P04, P05, None):
        if p is not None:
            m = runpy.run_path(str(p))
            work = {
                name: torch.empty(dims, device="cuda", dtype=dt)
                for name, dims, dt in m["_workspace_spec"](shape)
            }
            target = m["moe_bf16"]
            kw = {"out": torch.empty_like(gpu[0]), "workspace": work}
            name = p.parent.name
        else:
            name = "vllm-triton"
            target = fused_moe.fused_experts
            kw = {}
        result = target(*gpu, **kw)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = target(*gpu, **kw)
        out.fill_(float("nan"))
        graph.replay()
        cpuout = out.cpu()
        info = report(cpuout, expected)
        info["value"] = cpuout[row, col].item()
        print(label, name, info, file=sys.stderr, flush=True)
        outputs[name] = cpuout
        if p == P05:
            # Every slot is valid. Invert the scatter to find this token's
            # eight sorted activations. Contributions are already in slot order.
            route = work["sorted_ids"].long()
            indices = torch.argsort(route)[row * top_k : (row + 1) * top_k]
            actual_activation = work["activated"][indices].cpu()
            actual_contrib = work["contributions"][
                row * top_k : (row + 1) * top_k, col
            ].cpu()
        if p is not None:
            del work
        r["graphs"][name] = info
        del result, kw, graph, out
    r["compared_to_vllm"] = {
        name: report(o, outputs["vllm-triton"])
        for name, o in outputs.items()
        if name != "vllm-triton"
    }
    acts, contrib, ideal, diag = slot_reference(cpu, row, col)
    assert contrib.float().sum().bfloat16().item() == r["torch_value"]
    r["contributions"] = {
        "torch": contrib.tolist(),
        "flydsl": actual_contrib.tolist(),
        "f64_rounded": ideal.tolist(),
    }
    r["torch_sum"] = contrib.float().sum().item()
    r["flydsl_sum"] = actual_contrib.float().sum().item()
    r["f64_sum"] = ideal.float().sum().item()
    r["f64_bf16"] = ideal.float().sum().bfloat16().item()
    r["activations_mismatch"] = (acts != actual_activation).nonzero()[:10].tolist()
    r["differing_slots"] = [
        diag[k]
        for k in range(top_k)
        if contrib[k] != actual_contrib[k] or contrib[k] != ideal[k]
    ]
    for detail in r["differing_slots"]:
        slot = detail["slot"]
        mask = (acts[slot] != actual_activation[slot]).nonzero().flatten()
        detail["gpu_act_diff"] = [
            (j, acts[slot, j].item(), actual_activation[slot, j].item())
            for j in mask[:8].tolist()
        ]
    return r


if __name__ == "__main__":
    torch.set_num_threads(4)
    with contextlib.redirect_stdout(sys.stderr), torch.cuda.stream(torch.cuda.Stream()):
        diagnostic = run("q16384s", 7311, 1830)
    print(json.dumps(diagnostic, indent=2, allow_nan=False))
