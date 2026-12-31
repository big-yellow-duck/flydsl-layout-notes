"""Verify the capped Inkling 2 head against stock and the chosen unfused route.

Run python -m fp32_head.cap_bench OUT --plan PLAN --logits LOGITS --seed SEED.
PLAN is the raw screen winner file. LOGITS is the accepted FP32 eager table.
Use --reverse on the second card or on the second run on the APU.
"""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.logits_processor import LogitsProcessor

import integration
from integration.bench_heads import ORDERS, result
from integration.inkling_logits import RDNAInklingLogits
from .bench import prepare, profile, sample
from .ops import resolve as plain
from .search import SIZES, ROWS, make_plan
from .softcap import resolve


class Unfused(RDNAInklingLogits):
    forward = LogitsProcessor.forward


def bind(name, fallback):
    dispatch = integration.Dispatcher(
        torch.device("cuda", torch.cuda.current_device()),
        fallback,
        {},
        {},
        capturing=torch.cuda.is_current_stream_capturing,
        in_forward=lambda: True,
    )
    lib = integration._direct_override(dispatch, name)
    assert lib is not None
    integration._direct_ops[name] = getattr(
        torch.ops.rdna_flydsl_bf16, name + "_linear"
    )
    return lib, dispatch


def numeric(x, head, stock, trial, skip, uncapped):
    w = head.weight
    ref = stock(head, x, skip_gather=skip)
    got = trial(head, x, skip_gather=skip)
    assert (
        got.shape == ref.shape == (len(x), len(w))
        and got.dtype == ref.dtype == torch.float32
    )
    delta = float((got - ref).norm() / ref.norm())
    changed = int((got.argmax(1) != ref.argmax(1)).sum())
    idx = torch.linspace(0, len(w) - 1, 128, device=x.device).long()
    exact = (x.float() @ w.index_select(0, idx).float().T).div_(30.0).tanh_().mul_(30.0)
    rel = float((got.index_select(1, idx) - exact).norm() / exact.norm())
    del ref, got
    assert max(delta, rel) < 2e-5, (delta, rel)
    # Separate differences in dot-product summation from epilogue error.
    fn, cfg = plain({k: v for k, v in uncapped.items() if k != "fast_cap"})
    maximum = 0.0
    stress_changed = 0
    stress_relative = 0.0
    for scale in (0.01, 1.0, 30.0, 300.0):
        x.normal_(std=scale)
        a = fn(x, w, cfg).div_(30.0).tanh_().mul_(30.0)
        b = trial(head, x, skip_gather=skip)
        diff = float((a - b).abs().max())
        assert diff < 1e-4, (scale, diff)
        maximum = max(maximum, diff)
        if uncapped.get("fast_cap"):
            stress_changed += int((a.argmax(1) != b.argmax(1)).sum())
            stress_relative = max(stress_relative, float((a - b).norm() / a.norm()))
        del a, b
    x.normal_()
    return dict(
        relative_l2=delta,
        sample_l2_fp32=rel,
        changed_argmax_rows=changed,
        epilogue_max_abs=maximum,
        stress_changed=stress_changed,
        stress_relative=stress_relative,
    )


def check_case(
    head,
    stock,
    prior,
    trial,
    logits,
    capped,
    key,
    screen,
    accepted,
    evict,
    a,
    incumbent=None,
):
    dims = tuple(map(int, key.split("/")[1:]))
    m, n, k, s = dims
    assert tuple(head.weight.shape) == (n, k) and s == k
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    skip = head.tp_size > 1
    for table in (logits.eager, capped.eager, integration._capped_shapes):
        table.clear()
    if key in accepted:
        logits.eager[dims] = plain(accepted[key])
    spec = dict(screen[key], kernel="capped_wmma")
    fn, cfg = resolve(spec)
    hit = []

    def chk(x, w, c):
        hit.append(True)
        return fn(x, w, c)

    capped.eager[dims] = chk, cfg
    integration._capped_shapes.add(dims)
    errors = numeric(x, head, stock, trial, skip, screen[key])
    assert len(hit) == 5, (key, hit)
    capped.eager[dims] = fn, cfg

    def baseline():
        return stock(head, x, skip_gather=skip)

    def old():
        return prior(head, x, skip_gather=skip)

    def fused():
        return trial(head, x, skip_gather=skip)

    out = dict(spec=spec, prior=accepted.get(key), skip_gather=skip, **errors)
    for f in (baseline, old, fused):
        f()
    if a.profile:
        for label, f in [("stock", baseline), ("prior", old), ("fly", fused)]:
            profile(key.replace("/", "_") + "_" + label, f, a.rounds, evict)
        return out
    # Two independently duplicated baselines. Within a round all calls see
    # identical inputs and all six permutations are covered in each block.
    blocks = {t: dict(cold=[[], [], []], warm=[[], [], []]) for t in ("stock", "prior")}
    if incumbent:
        out["incumbent"] = incumbent
        previous = resolve(incumbent)
        capped.eager[dims] = previous
        fused()
        capped.eager[dims] = fn, cfg
        blocks["incumbent"] = dict(cold=[[], [], []], warm=[[], [], []])
    for r in range(-3, a.rounds):
        x.normal_()
        for t in blocks if r % 2 == 0 else reversed(blocks):
            ctrl = old if t == "prior" else baseline
            for i in ORDERS[r % len(ORDERS)]:
                if incumbent:
                    capped.eager[dims] = (
                        previous if t == "incumbent" and i != 2 else (fn, cfg)
                    )
                f = fused if i == 2 or t == "incumbent" else ctrl
                evict.sum()
                cold = sample(f)
                warm = sample(f)
                if r >= 0:
                    blocks[t]["cold"][i].append(cold)
                    blocks[t]["warm"][i].append(warm)
    for b in blocks.values():
        b["summary"] = result(b["cold"], b["warm"])
    out.update(
        blocks=blocks,
        passed=not errors["changed_argmax_rows"]
        and not errors["stress_changed"]
        and errors["stress_relative"] < 2e-5
        and all(s["pass"] for b in blocks.values() for s in b["summary"].values()),
    )
    return out


def run(a):
    props = torch.cuda.get_device_properties(0)
    arch = props.gcnArchName.split(":")[0]
    screen = json.loads(a.plan.read_bytes())
    extra = json.loads(a.extra.read_bytes()) if a.extra else None
    plan = make_plan(screen, extra)
    accepted = json.loads(a.logits.read_bytes())
    assert plan and all(k.startswith(arch + "/") for k in plan)
    assert all(screen[k] == v for k, v in accepted.items())
    incumbents = {}
    if a.stable:
        assert not a.challenger and a.incumbent and not a.extra
        offered = json.loads(a.stable.read_bytes())
        incumbents = json.loads(a.incumbent.read_bytes())
        assert offered and offered.keys() <= incumbents.keys()
        assert all(
            spec == dict(incumbents[k], kernel="head_wmma", fast_cap=True)
            and not incumbents[k].get("fast_cap")
            for k, spec in offered.items()
        )
        assert offered.keys() <= screen.keys()
        screen.update(offered)
        plan = offered
    if a.challenger:
        assert a.incumbent and not a.extra and not a.profile
        offered = json.loads(a.challenger.read_bytes())
        assert offered and offered.keys() <= plan.keys()
        assert all(v["kernel"] == "head_wmma" for v in offered.values())
        incumbents = json.loads(a.incumbent.read_bytes())
        assert all(plan[k] == v for k, v in incumbents.items())
        plan = offered
        screen.update(offered)
    if extra:
        screen.update(extra)
    meta = dict(
        arch=arch,
        stage="profile" if a.profile else "capped",
        seed=a.seed,
        rounds=a.rounds,
        reverse=a.reverse,
        device=str(props),
        torch_version=torch.__version__,
        vllm_version=version("vllm"),
        flydsl=version("flydsl"),
        plan_sha=hashlib.sha256((a.extra or a.plan).read_bytes()).hexdigest(),
        logits_sha=hashlib.sha256(a.logits.read_bytes()).hexdigest(),
    )
    if a.challenger or a.stable:
        meta.update(
            plan_sha=hashlib.sha256(
                (a.stable or a.challenger).read_bytes()
            ).hexdigest(),
            incumbent_sha=hashlib.sha256(a.incumbent.read_bytes()).hexdigest(),
        )
    print(meta, flush=True)
    done = set()
    if a.out.exists():
        for line in a.out.read_text().splitlines():
            row = json.loads(line)
            assert all(row[k] == v for k, v in meta.items())
            done.add(row["key"])
    evict = torch.randn(64 << 20, device="cuda")
    rawlib, logits = bind("logits", integration._fp32_mm)
    caplib, capped = bind("capped", integration._plain_capped)
    try:
        with a.out.open("a") as out:
            for sid in sorted(a.ids, reverse=a.reverse):
                n, k = SIZES[sid]
                head, stock, trial = prepare(sid, a.seed)
                prior = Unfused(n, soft_cap=30.0)
                prior.head_dtype = torch.float32
                head.tp_size = 2 if n == 100512 else 1
                for m in sorted(a.ms, reverse=a.reverse):
                    key = f"{arch}/{m}/{n}/{k}/{k}"
                    if key in done or key not in plan:
                        continue
                    r = check_case(
                        head,
                        stock,
                        prior,
                        trial,
                        logits,
                        capped,
                        key,
                        screen,
                        accepted,
                        evict,
                        a,
                        incumbents.get(key),
                    )
                    print(
                        json.dumps(dict(id=sid, key=key, **meta, **r), allow_nan=False),
                        file=out,
                        flush=True,
                    )
                    print(
                        key,
                        r.get("passed"),
                        [
                            round(b["summary"]["evicted"]["min_saved_pct"], 2)
                            for b in r.get("blocks", {}).values()
                        ],
                        flush=True,
                    )
                del head
    finally:
        integration._capped_shapes.clear()
        for name in ("logits", "capped"):
            integration._direct_ops.pop(name, None)
        del rawlib, caplib


def ints(s):
    return [int(t) for t in s.split(",")]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument(
        "--extra",
        type=Path,
        help="Additional frozen head_wmma configs for previously untested shapes",
    )
    p.add_argument("--challenger", type=Path)
    p.add_argument(
        "--stable",
        type=Path,
        help="Frozen alternative cap on the same known WMMA geometry",
    )
    p.add_argument("--incumbent", type=Path)
    p.add_argument("--logits", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--rounds", type=int, default=24)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--ids", type=ints, default=list(SIZES))
    p.add_argument("--ms", type=ints, default=ROWS)
    p.add_argument("--profile", action="store_true")
    a = p.parse_args()
    assert a.profile or (a.rounds >= 6 and a.rounds % 6 == 0)
    torch.set_float32_matmul_precision("highest")
    with (
        torch.inference_mode(),
        set_current_vllm_config(VllmConfig()),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        run(a)
