"""One HIP event interval per captured replay, with fixed-order numerical checks."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import torch
from hc_gated import bench as clock
from lab1151 import graph_events
from vllm.config import VllmConfig, set_current_vllm_config

from common import dispatch

from . import data
from .grid import ALL, BASE, SIZES, key


def launch(spec, rows):
    fn = dispatch(spec or "vllm")
    fn(*rows[0])
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        outputs = [fn(a, w) for a, w in rows]
    return g, outputs


def check(graphs, rows):
    x, w = rows[0]
    m = len(x)
    n = len(w)
    idx = torch.linspace(0, n - 1, min(64, n), device=w.device).long()
    gold = x.float() @ w[idx].float().T
    outputs = []
    for g, ys in graphs:
        for y in ys:
            assert y.dtype == torch.bfloat16 and y.shape == (m, n) and y.is_contiguous()
            y.fill_(float("nan"))
        g.replay()
        values = torch.stack(ys)
        g.replay()
        assert torch.isfinite(values).all()
        assert torch.equal(values.view(torch.int16), torch.stack(ys).view(torch.int16))
        outputs.append(values)
    counts = []
    errors = []
    for y in outputs:
        count = int((y.view(torch.int16) != outputs[0].view(torch.int16)).sum())
        err = float((y[0, :, idx].float() - gold).norm() / gold.norm().clamp_min(1e-20))
        assert 0 <= err < 0.007, err
        counts.append(count)
        errors.append(err)
    assert counts[:2] == [0, 0] and errors[0] == errors[1]
    return counts, errors


def signature(args):
    src = hashlib.sha256()
    for f in (
        Path(__file__),
        Path(data.__file__),
        Path(clock.__file__),
        Path(graph_events.__file__),
        args.plan,
        args.controls,
    ):
        src.update(f.read_bytes())
    return src.hexdigest()


def one(args, name, sid, m, offset, specs, current, rows, input_sha, evict, source):
    graphs = [launch(p, rows) for p in (None, None, current, *specs)]
    counts, errors = check(graphs, rows)
    if args.hold:
        assert len(specs) == 1 and counts[-1] == 0 and args.rounds == 24
    order_seed = args.seed + sid * 32768 + m * 1024 + offset
    result = clock.trial(graphs, args.rounds, order_seed, evict, len(rows))
    phase = "rotate" if len(rows) > 1 else "read"
    medians = list(map(median, result["times"][phase]))
    best = min(medians[3:])
    print(
        name,
        offset,
        counts[2],
        max(counts[3:]),
        sum(c == 0 for c in counts[3:]),
        "of",
        len(specs),
        [round(t, 3) for t in (*medians[:3], best)],
        flush=True,
    )
    return {
        "key": name,
        "id": sid,
        "m": m,
        "layers": len(rows),
        "weights": "checkpoint",
        "input_sha": input_sha,
        "control": current,
        "offset": offset,
        "specs": specs,
        "rounds": args.rounds,
        "seed": args.seed,
        "reverse": args.reverse,
        "hold": args.hold,
        "source": source,
        "changes": counts,
        "errors": errors,
        "clock": graph_events.CLOCK,
        **result,
    }


@torch.inference_mode()
def main(args):
    assert (
        torch.cuda.get_device_properties(0).gcnArchName.partition(":")[0] == "gfx1151"
    )
    plan = json.loads(args.plan.read_bytes())
    table = json.loads(args.controls.read_bytes())
    signed = signature(args)
    torch.manual_seed(args.seed)
    clock.sample = graph_events.sample
    tags = {SIZES[s]: s for s in args.ids}
    runs = {}
    for name in plan:
        m, n, k, s = map(int, name.split("/")[1:])
        sid = tags.get((n, k, s))
        if sid is not None:
            assert key(sid, m) == name
            runs.setdefault(sid, []).append(m)
    assert runs
    assert not args.hold or (not args.fake and not args.check)
    path = BASE / f"{args.tag}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        set_current_vllm_config(VllmConfig()),
        path.open("x") as out,
    ):
        evict = torch.ones(64 << 20, device="cuda")
        for sid in sorted(runs, reverse=args.reverse):
            ws = data.weights(sid, args.single)
            for m in sorted(runs[sid], reverse=args.reverse):
                name = key(sid, m)
                rows, digest = data.operands(sid, m, ws, fake=args.fake)
                specs = plan[name]
                if isinstance(specs, dict):
                    specs = [specs]
                if args.check:
                    graphs = [
                        launch(s, rows) for s in (None, None, table.get(name), *specs)
                    ]
                    counts, errors = check(graphs, rows)
                    record = {
                        "key": name,
                        "id": sid,
                        "m": m,
                        "changes": counts,
                        "layer_count": len(rows),
                        "source": signed,
                        "input_sha": digest,
                        "errors": errors,
                        "specs": specs,
                        "current": table.get(name),
                    }
                    print(name, counts[2:], flush=True)
                    print(json.dumps(record), file=out, flush=True)
                    del graphs
                else:
                    for offset in range(0, len(specs), args.chunk):
                        row = one(
                            args,
                            name,
                            sid,
                            m,
                            offset,
                            specs[offset : offset + args.chunk],
                            table.get(name),
                            rows,
                            digest,
                            evict,
                            signed,
                        )
                        print(json.dumps(row, allow_nan=False), file=out, flush=True)
                del rows
            del ws


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--controls", type=Path, required=True)
    p.add_argument("--ids", nargs="+", type=int, default=ALL)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--chunk", type=int, default=12)
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--single", action="store_true")
    p.add_argument("--fake", action="store_true")
    p.add_argument("--hold", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--reverse", action="store_true")
    main(p.parse_args())
