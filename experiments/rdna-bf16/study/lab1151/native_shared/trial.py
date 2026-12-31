"""Test paired WMMA shared-projection candidates against captured vLLM projections.

Each job records HIP event intervals enclosing complete device replays.
A single process exercises the requested rank-local shapes on gfx1151.
"""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from statistics import median

import torch
from hc_gated import bench as clock
from integration.shared import _activation_mode
from lab1151 import graph_events
from safetensors.torch import load_file
from shared_mlp import bench, gate4, ordered, wide
from vllm.config import CompilationConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl as native


def digest(args):
    sources = [
        Path(mod.__file__) for mod in (gate4, ordered, wide, bench, clock, graph_events)
    ]
    paths = [Path(__file__), args.controls, *sources]
    if args.plan is not None:
        paths.append(args.plan)
    sign = hashlib.sha256()
    for path in paths:
        sign.update(path.read_bytes())
    return sign.hexdigest()


def call(act, m, mid, spec, *, up=native, down=native, collect=False):
    a, b = spec["up"], spec["down"]
    if a:
        p = gate4.parameters(
            m,
            mid,
            gate4.Schedule(**a),
            fused_activation=_activation_mode(act) == "compiled",
        )
    if b:
        q = gate4.down_parameters(m, mid, wide.Matrix(**b))

    def invoke(x, w, g, d):
        if a:
            h, s = gate4.checked((x, w, g), p)
        else:
            h, s = act(up(x, w, None)), torch.sigmoid(native(x, g, None))
        y = wide.checked(False, (h, d, s), q) if b else down(h, d, None) * s
        return (h, s, y) if collect else y

    return invoke


def pilot(args):
    d = asdict(wide.Matrix(waves_k=1, unroll=2))
    specs = []
    for pair in (0, 1, 2):
        s = gate4.Schedule(pair=pair)
        specs.append({"up": asdict(s), "down": d})
    specs.extend([{"up": specs[1]["up"], "down": None}, {"up": None, "down": d}])
    return {f"{m}/{tp}": specs for tp in args.tp for m in args.ms}


def compare(graphs):
    all_changes = []
    for graph, outputs in graphs:
        for row in outputs:
            for t in row:
                t.fill_(float("nan"))
        graph.replay()
        stored = torch.cat([t.reshape(-1) for row in outputs for t in row])
        graph.replay()
        repeat = torch.cat([t.reshape(-1) for row in outputs for t in row])
        assert torch.isfinite(stored).all()
        assert torch.equal(stored.view(torch.int16), repeat.view(torch.int16))
    for _, outputs in graphs:
        changed = []
        for ref, row in zip(graphs[0][1], outputs, strict=True):
            changed.append(
                torch.stack(
                    [
                        (x.view(torch.int16) != y.view(torch.int16)).sum()
                        for x, y in zip(ref, row, strict=True)
                    ]
                )
            )
        all_changes.append(torch.stack(changed).sum(0).tolist())
    assert all_changes[:2] == [[0, 0, 0], [0, 0, 0]]
    return all_changes


def inputs(args, m, tp, rank):
    mat = list(bench.weights(2112, args.layers, args.weights, tp, rank))
    capture_sha = None
    if args.inputs:
        assert args.weights
        path = args.inputs / f"{m}.safetensors"
        capture_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        records = [
            json.loads(line)
            for line in (args.inputs.parent / "capture.jsonl").read_text().splitlines()
        ]
        assert (
            records[0]["kv"] == "bfloat16" and records[0]["dtype"] == "torch.bfloat16"
        )
        (row,) = [r for r in records[1:] if r["m"] == m]
        assert row["sha256"]["shared"] == capture_sha
        payload = load_file(str(path))
        data = payload["x"]
        assert data.shape == (40, m, 2048) and data.dtype == torch.bfloat16
    rows = []
    for i, (w, g, d) in enumerate(mat):
        if args.inputs:
            # The scalar is replicated. The other three recorded weights
            # come from the first shard of each gate, up and down matrix.
            ref = payload["check"][i]
            assert g[0, 7].item() == ref[2].item()
            if rank == 0:
                tags = torch.stack(
                    [w[173, 119], w[len(w) // 2 + 209, 192], g[0, 7], d[89, 12]]
                )
                assert torch.equal(tags.cpu(), ref), (tp, rank, i)
        x = (
            data[i].cuda().contiguous()
            if args.inputs
            else w.new_empty((m, 2048)).normal_()
        )
        rows.append((x, w, g, d))
    return rows, capture_sha


def capture(act, m, mid, up, down, specs, data, collect):
    null = {"up": None, "down": None}
    f = call(act, m, mid, null, collect=collect)
    prior = call(act, m, mid, null, up=up, down=down, collect=collect)
    methods = [f, f, prior] + [call(act, m, mid, s, collect=collect) for s in specs]
    return [bench.capture(fn, data) for fn in methods]


def run(args, act):
    assert _activation_mode(act) == args.mode
    assert (
        torch.cuda.get_device_properties(0).gcnArchName.partition(":")[0] == "gfx1151"
    )
    assert 1 <= args.layers <= 40
    clock.sample = graph_events.sample
    torch.manual_seed(args.seed)
    table = json.loads(args.controls.read_bytes())
    plan = json.loads(args.plan.read_bytes()) if args.plan else pilot(args)
    evict = torch.ones(64 << 20, device="cuda")
    source = digest(args)
    with args.out.open("x") as out:
        for key in sorted(plan, reverse=args.reverse):
            m, tp = map(int, key.split("/"))
            rank = tp - 1 if args.reverse else 0
            mid = 512 // tp
            data, capture_sha = inputs(args, m, tp, rank)
            pu, up = bench.independent(table, "gfx1151", m, mid * 2, 2048, 2112)
            pd, down = bench.independent(table, "gfx1151", m, 2048, mid, mid)
            for offset in range(0, len(plan[key]), args.chunk):
                specs = plan[key][offset : offset + args.chunk]

                changes = compare(capture(act, m, mid, up, down, specs, data, True))
                work = capture(act, m, mid, up, down, specs, data, False)
                errors = bench.check(work)
                if args.hold:
                    assert (
                        len(specs) == 1
                        and args.layers in (1, 40)
                        and args.rounds % 24 == 0
                    )
                    assert changes[3] == [0, 0, 0] and errors[3] == 0
                timing = clock.trial(
                    work,
                    args.rounds,
                    args.seed + m + offset + tp * 31,
                    evict,
                    args.layers,
                )
                stats = [
                    round(median(ts), 3)
                    for ts in timing["times"]["rotate" if args.layers > 1 else "read"]
                ]
                print(key, offset, "changes", changes[3:], "us", stats, flush=True)
                result = {
                    "key": key,
                    "offset": offset,
                    "specs": specs,
                    "m": m,
                    "tp": tp,
                    "rank": rank,
                    "control": {"up": pu, "down": pd},
                    "layers": args.layers,
                    "seed": args.seed,
                    "reverse": args.reverse,
                    "rounds": args.rounds,
                    "source": source,
                    "weights": bool(args.weights),
                    "inputs": str(args.inputs) if args.inputs else None,
                    "input_sha": capture_sha,
                    "control_sha": hashlib.sha256(
                        args.controls.read_bytes()
                    ).hexdigest(),
                    "activation": args.mode,
                    "errors": errors,
                    "changes": changes,
                    "hold": args.hold,
                    "clock": graph_events.CLOCK,
                    **timing,
                }
                print(json.dumps(result, allow_nan=False), file=out, flush=True)
                del work


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--plan", type=Path)
    p.add_argument("--controls", type=Path, required=True)
    p.add_argument("--weights", type=Path)
    p.add_argument("--inputs", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--layers", type=int, default=12)
    p.add_argument("--chunk", type=int, default=12)
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--hold", action="store_true")
    p.add_argument("--mode", choices=["hip", "compiled"], default="hip")
    p.add_argument("--ms", type=int, nargs="+", default=[8])
    p.add_argument("--tp", type=int, nargs="+", default=[1, 2], choices=[1, 2])
    a = p.parse_args()
    cfg = VllmConfig(
        compilation_config=CompilationConfig(
            mode=3, custom_ops=["none" if a.mode == "compiled" else "all"]
        )
    )
    with (
        torch.inference_mode(),
        set_current_vllm_config(cfg),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        run(a, SiluAndMul())


if __name__ == "__main__":
    main()
