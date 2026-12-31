"""Fast screening with a rotating-weight graph, joint schedule search and baseline race.
The timings are for ranking. Decisions are made from independent validation runs.
"""

import time, statistics, random, math, argparse, sys, gc
from vllm.config import VllmConfig, set_current_vllm_config
from common import torch, key, RUNS, PRIOR, shape, layer, dispatch, SHAPES, json, Path
from configs import candidates
from tune import sample

med = statistics.median


def make_case(sid, layout, num):
    ws = [layer(sid, layout) for _ in range(num)]
    return ws


def cap(op, xs, ws):
    op(xs[0], ws[0])
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        ys = [op(x, w) for x, w in zip(xs, ws)]
    return g, ys


def time_race(graphs, rounds, reps, seed):
    order = list(range(len(graphs)))
    rng = random.Random(seed)
    race = [[] for _ in graphs]
    for r in range(rounds + 1):
        if r % 2:
            order.reverse()
        else:
            rng.shuffle(order)
        for i in order:
            us = sample(graphs[i][0], reps)
            if r:
                race[i].append(us)
    return race


def pilot(ws, m, configs, rounds, seed, ncheck):
    n, k = ws[0].shape
    xs = torch.randn(len(ws), m, k, device="cuda", dtype=ws[0].dtype).unbind()
    refcols = torch.linspace(0, n - 1, min(n, 64), device="cuda").long()
    rows = torch.linspace(0, m - 1, min(m, 256), device="cuda").long()
    ref = xs[0].index_select(0, rows).float() @ ws[0].index_select(0, refcols).float().T
    ctrls = ["vllm", "torch"]
    prev = PRIOR.get(key(m, ws[0]))
    if prev and prev not in configs:
        configs.append(prev)
    ops = ctrls + configs
    # Bound transient output storage on the UMA GPU, even for prefill of a large vocabulary.
    # The largest vocabulary outputs occupy 4 GiB each. Allow several
    # candidates to share the same two controls on this 61-GiB UMA system.
    budget = (20 if m * n >= 1 << 28 else 7) << 30
    capacity = min(192, max(1, budget // (2 * m * n * len(ws)) - 2))
    records = []
    for lo in range(0, len(configs), capacity):
        part = ctrls + configs[lo : lo + capacity]
        graphs = []
        errors = []
        for spec in part:
            op = dispatch(spec)
            g, ys = cap(op, xs, ws)
            assert all(
                y.shape == (m, n) and y.dtype == xs[0].dtype and y.is_contiguous()
                for y in ys
            )
            y = ys[0]
            if ncheck:
                y.fill_(float("nan"))
            g.replay()
            observed = y.index_select(0, rows).index_select(1, refcols).float()
            err = float((observed - ref).norm() / ref.norm())
            if not err < 0.003:
                raise ArithmeticError((spec, m, n, k, err))
            errors.append(err)
            graphs.append((g, ys))
        reps = max(1, min(64, math.ceil(220 / sample(graphs[0][0], 2))))
        times = time_race(graphs, rounds, reps, seed)
        records.extend(
            [
                dict(
                    spec=spec,
                    samples=[round(t / len(ws), 4) for t in samples],
                    us=round(med(samples) / len(ws), 4),
                    rel_l2=err,
                    group=lo,
                    reps=reps,
                )
                for spec, samples, err in zip(part, times, errors)
            ]
        )
        del graphs, g, y, ys
    return records


def benchmark(args):
    name = RUNS / (args.tag + ".jsonl")
    done = set()
    if name.exists():
        done = {r["route"] for r in map(json.loads, name.read_text().splitlines())}
    ids = (
        list(map(int, args.ids.split(",")))
        if args.ids != "all"
        else list(range(len(SHAPES)))
    )
    ms = list(map(int, args.ms.split(",")))
    if args.reverse:
        ids.reverse()
    plan = json.loads((RUNS / (args.plan + ".json")).read_text()) if args.plan else None
    assert torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx1151"
    print(vars(args))
    with name.open("a") as out:
        for sid in ids:
            n, k = shape(sid)
            head = SHAPES[sid]["kind"] == "head"
            if plan and not any(f"/{n}/{k}/" in r for r in plan):
                continue
            layouts = ["loaded"]
            if (head or args.compact_all) and args.compact and k % 1024 == 0:
                layouts.append("compact")
            for layout in layouts:
                count = min(
                    args.max_copies, max(1, math.ceil((args.mib << 20) / (2 * n * k)))
                )
                torch.manual_seed(args.seed + sid)
                ws = make_case(sid, layout, count)
                for m in ms:
                    route = key(m, ws[0])
                    if route in done:
                        continue
                    if plan is not None:
                        pool = plan.get(route, [])
                    else:
                        pool = candidates(m, n, k, args.mode)
                    if not pool:
                        continue
                    seed = sid * 10000 + m + args.seed
                    torch.manual_seed(seed)
                    use = count if m <= 128 else 1
                    start = time.monotonic()
                    results = pilot(ws[:use], m, pool, args.rounds, seed, args.ncheck)
                    fastest = min(
                        (r for r in results if isinstance(r["spec"], dict)),
                        key=lambda r: r["us"],
                    )
                    best = fastest["us"]
                    ctrl = results[0]["us"]
                    print(
                        time.strftime("%T"),
                        sid,
                        route,
                        layout,
                        use,
                        len(pool),
                        round(ctrl, 2),
                        round(results[1]["us"], 2),
                        round(best, 2),
                        round(100 * (1 - best / ctrl), 1),
                        fastest["spec"],
                        round(time.monotonic() - start, 2),
                    )
                    print(
                        json.dumps(
                            dict(
                                id=sid,
                                m=m,
                                n=n,
                                k=k,
                                stride=ws[0].stride(0),
                                route=route,
                                layout=layout,
                                count=use,
                                results=results,
                                rounds=args.rounds,
                                seed=args.seed,
                            ),
                            allow_nan=False,
                            separators=(",", ":"),
                        ),
                        file=out,
                        flush=True,
                    )
                    done.add(route)
                del ws


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--mode", default="pilot")
    p.add_argument("--plan")
    p.add_argument("--ids", default="109,4,24,110,126")
    p.add_argument("--ms", default="1,2,4,8")
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--mib", type=int, default=72)
    p.add_argument("--max-copies", type=int, default=12)
    p.add_argument("--compact", action="store_true")
    p.add_argument("--compact-all", action="store_true")
    p.add_argument("--seed", type=int, default=34873)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--ncheck", action="store_true")
    with (
        torch.inference_mode(),
        set_current_vllm_config(VllmConfig()),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        benchmark(p.parse_args())
