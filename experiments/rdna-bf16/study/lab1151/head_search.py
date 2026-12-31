"""GPU search for scratch-free, selected Inkling soft-cap heads on gfx1151."""

import argparse, json, random
from statistics import median
from pathlib import Path
import torch
from vllm.config import VllmConfig, set_current_vllm_config
from fp32_head.bench import sample, prepare
from fp32_head.search import SIZES
from fp32_head.softcap import resolve

ROOT = Path(__file__).resolve().parent
R = ROOT / "runs"


def compare(key, head, stock, candidates, seed, rounds):
    m, n, k, _ = map(int, key.split("/")[1:])
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    w = head.weight
    ref = stock(head, x, skip_gather=True)
    assert ref.shape == (m, n) and ref.dtype == torch.float32
    ids = torch.linspace(0, n - 1, 160, device=w.device).long()
    expected = (
        (x.float() @ w.index_select(0, ids).float().T).div_(30.0).tanh_().mul_(30.0)
    )
    functions = []
    samples = []
    for spec in candidates:
        op, c = resolve(spec)

        def call(op=op, c=c):
            return op(x, w, c)

        y = call()
        assert y.dtype == ref.dtype and y.shape == ref.shape
        err = float((y.index_select(1, ids) - expected).norm() / expected.norm())
        assert err < 2e-5, (key, spec, err)
        del y
        functions.append(call)
        samples.append(dict(spec=spec, error=err, us=[]))
    del ref
    rng = random.Random(seed)
    order = list(range(len(samples)))
    for r in range(rounds):
        if r % 2 == 0:
            rng.shuffle(order)
        else:
            order.reverse()
        x.normal_()
        for j in order:
            samples[j]["us"].append(sample(functions[j]))
    for entry in samples:
        entry["median"] = median(entry["us"])
    return samples


def screen(tag, plan, rounds, seed, reverse):
    assert (
        torch.cuda.get_device_properties(0).gcnArchName.partition(":")[0] == "gfx1151"
    )
    old = json.loads((R / "fplan.json").read_bytes())
    covered = set()
    output = R / (tag + ".jsonl")
    if output.exists():
        with output.open() as f:
            for row in map(json.loads, f):
                assert row["seed"] == seed and row["rounds"] == rounds
                covered.add(row["key"])
    with output.open("a") as out:
        for sid in sorted(SIZES, reverse=reverse):
            n, k = SIZES[sid]
            cases = [
                key
                for key in plan
                if key.endswith(f"/{n}/{k}/{k}") and key not in covered
            ]
            if not cases:
                continue
            head, stock, _ = prepare(sid, seed)
            for key in sorted(cases, reverse=reverse):
                prior = dict(old[key], kernel="capped_wmma")
                vals = [prior] + [s for s in plan[key] if s != prior]
                items = compare(key, head, stock, vals, seed + sid, rounds)
                winner = min(items, key=lambda v: v["median"])
                print(
                    key,
                    len(items),
                    round(items[0]["median"], 2),
                    round(winner["median"], 2),
                    round(100 * (1 - winner["median"] / items[0]["median"]), 2),
                    flush=True,
                )
                row = dict(key=key, id=sid, rounds=rounds, seed=seed, options=items)
                print(json.dumps(row, allow_nan=False), file=out, flush=True)
            del head, stock


def best(tag, dual=False):
    with (R / (tag + ".jsonl")).open() as f:
        for row in map(json.loads, f):
            key = row["key"]
            opts = row["options"]
            if len(opts) < 2:
                continue
            ordered = sorted(opts[1:], key=lambda v: v["median"])
            gain = 1 - ordered[0]["median"] / opts[0]["median"]
            if dual:
                if gain < 0.006:
                    continue
                yield key, dict(ordered[0]["spec"], kernel="head_wmma")
            else:
                for n in (100512, 201024):
                    yield (
                        key.replace("/100512/", f"/{n}/"),
                        [v["spec"] for v in ordered[:6]],
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--final", action="store_true")
    a = p.parse_args()
    with torch.inference_mode(), set_current_vllm_config(VllmConfig()):
        if a.final:
            plan = dict(best("head_scan"))
        else:
            plan = json.loads((R / "head_short.json").read_bytes())
        screen(
            a.tag, plan, 10 if a.final else 4, 832451 if a.final else 852193, a.final
        )
        if a.final:
            shortlisted = dict(best(a.tag, True))
            print(len(shortlisted), "shortlisted")
            (R / "head_challenge.json").write_text(
                json.dumps(shortlisted, sort_keys=True, indent=2) + "\n"
            )
