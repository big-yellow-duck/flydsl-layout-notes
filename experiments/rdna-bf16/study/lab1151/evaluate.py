"""Held-out graph comparisons in both orders with numerical checks.

Read-only cache displacement is kept out of the timed region. Distinct matrices
rotate per replay for skinny dense layers. Large prefill and head tests use
one matrix when there is already enough work per replay.
"""

import argparse, statistics, time, random, math, hashlib, gc
import torch, vllm
from importlib.metadata import version
from vllm.config import VllmConfig, set_current_vllm_config
from common import RUNS, ROOT, SHAPES, PRIOR, key, shape, layer, dispatch, json
from explore import cap, make_case
from graph_events import CLOCK, sample

med = statistics.median
REAL_COUNT = {
    **{j: 3 for j in [161, 162, 163, 164, 165, 167, 172]},
    **{j: 5 for j in [166, 168, 169, 170, 171, 173, 174]},
    109: 30,
    93: 40,
    113: 48,
    114: 30,
    118: 10,
    119: 30,
    121: 56,
    123: 28,
    124: 20,
    130: 48,
    136: 16,
    138: 8,
    139: 40,
    24: 40,
    110: 10,
    115: 30,
    116: 10,
    117: 40,
    112: 40,
    111: 81,
    155: 80,
    126: 20,
    125: 28,
    129: 48,
    122: 56,
    141: 40,
    140: 8,
    137: 16,
    145: 48,
    133: 42,
    150: 55,
    149: 11,
    157: 66,
}
INK = {113, 129, 130, 145, *range(121, 127), *range(136, 142)}


def copies(sid, m, n, k, full):
    if SHAPES[sid]["kind"] == "head" or m > 128:
        return 1
    if full and sid in REAL_COUNT:
        return min(REAL_COUNT[sid], (1750 << 20) // (2 * n * k))
    return min(12, max(1, math.ceil((192 << 20) / (2 * n * k))))


def accuracy(gs, xs, ws, all_layers):
    m, k = xs[0].shape
    n = ws[0].size(0)
    for x in xs:
        x.normal_()
    for g, ys in gs:
        for y in ys:
            y.fill_(float("nan"))
        g.replay()
        assert all(
            y.dtype == xs[0].dtype and y.shape == (m, n) and y.is_contiguous()
            for y in ys
        )
    valid = range(len(xs)) if all_layers else [0]
    cols = torch.linspace(0, n - 1, min(n, 128), device="cuda").long()
    refs = [xs[j].float() @ ws[j].index_select(0, cols).float().T for j in valid]
    stats = []
    for i, (_, ys) in enumerate(gs):
        fp = torch.zeros((), device="cuda")
        diff = fp
        for j, ref in zip(valid, refs):
            y = ys[j]
            fp = torch.maximum(
                fp, (y.index_select(1, cols).float() - ref).norm() / ref.norm()
            )
            if i:
                for start in range(0, m, 256):
                    base = gs[0][1][j][start : start + 256].float()
                    diff = torch.maximum(
                        diff,
                        (y[start : start + 256].float() - base).norm() / base.norm(),
                    )
        stats.append([float(fp), float(diff)])
        if not (float(fp) < 0.003 and float(diff) < 0.006):
            raise ArithmeticError((i, m, n, k, stats))
    return stats


def race(specs, ws, m, evict, rounds, seed, duplicate, full, repeat):
    n, k = ws[0].shape
    xs = torch.randn(len(ws), m, k, device=ws[0].device, dtype=ws[0].dtype).unbind()
    graphs = [cap(dispatch(spec), xs, ws) for spec in specs]
    errs = accuracy(graphs, xs, ws, full)
    warm = (
        [cap(dispatch(spec), xs[:1], ws[:1]) for spec in specs]
        if repeat and len(ws) > 1
        else graphs
    )
    # Duplicate measurements of the same baseline quantify control drift.
    order = list(range(len(graphs)))
    if duplicate:
        order.append(0)
    rcount = len(order)
    rng = random.Random(seed)
    stream = [[] for _ in order]
    hot = [[] for _ in order]
    reps = max(1, min(64, round(350 / sample(warm[0][0], 2))))
    schedule = list(range(rcount))
    first = []
    for r in range(rounds + 2):
        if r % 2:
            schedule.reverse()
        else:
            rng.shuffle(schedule)
        if r >= 2:
            first.append(schedule.copy())
        for idx in schedule:
            i = order[idx]
            # Read-only displacement, avoiding a dirty-cache writeback bias.
            evict.sum()
            cold = sample(graphs[i][0], 1) / len(ws)
            if r >= 2:
                stream[idx].append(round(cold, 4))
            if repeat:
                warm[i][0].replay()
                t = sample(warm[i][0], reps)
                if r >= 2:
                    hot[idx].append(round(t, 4))
    return dict(
        specs=specs,
        clock=CLOCK,
        errors=errs,
        stream=stream,
        warm=hot,
        rounds=rounds,
        order=first,
        reps=reps,
        duplicate=duplicate,
        count=len(ws),
    )


def process(args):
    tag = args.tag
    f = RUNS / (tag + ".jsonl")
    planpath = RUNS / (args.plan + ".json")
    plan = json.loads(planpath.read_text())
    seed = args.seed
    prop = torch.cuda.get_device_properties(0)
    assert prop.gcnArchName.split(":")[0] == "gfx1151"
    metadata = dict(
        clock=CLOCK,
        plan_hash=hashlib.sha256(planpath.read_bytes()).hexdigest(),
        device=str(prop),
        torch_version=torch.__version__,
        vllm=vllm.__version__,
        flydsl=version("flydsl"),
        source=str(vllm.__file__),
        **vars(args),
    )
    mp = f.with_suffix(".json")
    if mp.exists():
        assert json.loads(mp.read_text()) == metadata
    else:
        mp.write_text(json.dumps(metadata, indent=2))
    done = (
        {json.loads(line)["route"] for line in f.read_text().splitlines()}
        if f.exists()
        else set()
    )
    table = {shape(i): i for i in range(len(SHAPES))}
    tasks = {}
    for route, configs in plan.items():
        if route in done or not configs:
            continue
        _, m, n, k, s = route.split("/")
        m, n, k, s = map(int, (m, n, k, s))
        sid = table[n, k]
        tasks.setdefault((sid, n, k, s), []).append((m, route, configs))
    jobs = list(tasks)
    rng = random.Random(seed)
    if args.reverse:
        jobs.reverse()
    if args.random:
        rng.shuffle(jobs)
    evict = torch.randn(24 << 20, device="cuda")
    print(metadata)
    with f.open("a") as out:
        for sid, n, k, s in jobs:
            work = tasks[(sid, n, k, s)]
            if args.reverse:
                work.reverse()
            torch.manual_seed(seed + sid)
            count = max(copies(sid, m, n, k, args.full) for m, _, _ in work)
            ws = make_case(sid, "loaded" if s != k else "compact", count)
            assert ws[0].stride(0) == s
            for m, route, configs in work:
                spec = [args.caller]
                if args.caller == "vllm" and (args.torch or sid in INK):
                    spec.append("torch")
                if args.caller == "vllm" and route in PRIOR and args.prior:
                    spec.append(PRIOR[route])
                for c in configs:
                    if c not in spec:
                        spec.append(c)
                case_seed = seed + sid * 10000 + m
                torch.manual_seed(case_seed)
                cnt = copies(sid, m, n, k, args.full)
                rounds = args.rounds
                if args.adaptive:
                    work_t = max(m * n * k / 12e12, n * k / 1e11)
                    rounds = min(
                        rounds,
                        max(
                            getattr(args, "min_rounds", 6), 2 * math.ceil(0.12 / work_t)
                        ),
                    )
                res = race(
                    spec,
                    ws[:cnt],
                    m,
                    evict,
                    rounds,
                    case_seed,
                    args.duplicate,
                    args.full,
                    not args.skip_repeat,
                )
                record = dict(id=sid, m=m, n=n, k=k, stride=s, route=route, **res)
                print(
                    json.dumps(record, separators=(",", ":"), allow_nan=False),
                    file=out,
                    flush=True,
                )
                times = [round(med(t), 3) for t in res["stream"]]
                print(
                    time.strftime("%T"),
                    sid,
                    route,
                    cnt,
                    times,
                    "warm",
                    [round(med(t), 3) for t in res["warm"] if t],
                )
            del ws


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("plan")
    p.add_argument("--rounds", type=int, default=24)
    p.add_argument(
        "--min-rounds", type=int, choices=(6, 12, 18, 24), default=argparse.SUPPRESS
    )
    p.add_argument("--seed", type=int, default=74637)
    p.add_argument("--caller", choices=("vllm", "torch", "mm"), default="vllm")
    for option in [
        "reverse",
        "random",
        "full",
        "torch",
        "prior",
        "duplicate",
        "skip-repeat",
        "adaptive",
    ]:
        p.add_argument("--" + option, action="store_true")
    with (
        torch.inference_mode(),
        set_current_vllm_config(VllmConfig()),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        process(p.parse_args())
