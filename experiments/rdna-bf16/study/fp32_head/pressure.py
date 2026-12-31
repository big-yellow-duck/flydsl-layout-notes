"""Confirm new scratch-free Inkling Mini tiles through the full processor.

A changed FP32 projection also changes the unfused reference for its soft cap.
Measure the proposed cap against both references, then requalify the incumbent
cap against the new FP32 projection. Keep timing blocks and seeds separate.
"""

from argparse import ArgumentParser
from contextlib import ExitStack
import csv
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from statistics import median

from hc_gated.review import save, packed

runs = Path(__file__).resolve().parents[1] / "lab1151/runs"
folder = runs / "head_pressure"
base = runs / "isa_base"
files = {mode: base / (mode + "_eager_routes.json") for mode in ("logits", "capped")}
stages = ("plain", "joint", "keep", "cap_only")


def load(p):
    return json.loads(p.read_bytes())


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def nominate():
    table = load(runs / "pres_finalists.json")
    assert len(table) == 4
    good = set()
    with (runs / "isa_pres_short.csv").open() as f:
        for row in csv.DictReader(f):
            if not any(
                int(row[k])
                for k in (
                    "private_segment_fixed_size",
                    "scratch",
                    "vgpr_spill_count",
                    "sgpr_spill_count",
                )
            ):
                assert int(row["wmma"]) > 0 and row["wavefront_size"] == "32"
                good.add((row["key"], packed(json.loads(row["spec"]))))
    assert all((key, packed(c)) in good for key, cs in table.items() for c in cs)
    prior = {mode: load(p) for mode, p in files.items()}
    prior["original"] = load(base / "routes.json")
    samples = {}
    for reverse, tag in enumerate(("pres_a", "pres_b")):
        found = set()
        for line in (runs / (tag + ".jsonl")).read_text().splitlines():
            r = json.loads(line)
            k = r["key"]
            mode = r["mode"]
            assert (
                r["reverse"] == bool(reverse) and r["seed"] == (712931, 418371)[reverse]
            )
            assert (k, mode) not in found
            found.add((k, mode))
            ctl, *cases = r["options"]
            assert ctl["spec"] == prior[mode][k]
            for record in r["options"]:
                assert (
                    0 <= record["error"] < (0.003 if mode == "original" else 2e-5)
                    and len(record["times"]) == 12
                )
                assert all(0 < t < 1e6 for t in record["times"])
            expected = [
                c
                for c in table[k]
                if c["kernel"]
                == {
                    "original": "pipeline",
                    "capped": "capped_wmma",
                    "logits": "head_wmma",
                }[mode]
                and c != ctl["spec"]
            ]
            assert [c["spec"] for c in cases] == expected
            for item in cases:
                ratios = [
                    x / y for x, y in zip(item["times"], ctl["times"], strict=True)
                ]
                samples.setdefault((k, mode), {}).setdefault(
                    packed(item["spec"]), []
                ).append(
                    max(median(ratios), median(item["times"]) / median(ctl["times"]))
                )
        assert len(found) == 9
    result = {k: {} for k in table}
    for (k, mode), choices in sorted(samples.items()):
        assert all(len(x) == 2 for x in choices.values())
        spec = min(choices, key=lambda c: (max(choices[c]), sum(choices[c]), c))
        result[k][mode] = json.loads(spec)
    assert all(set(files) <= set(v) for v in result.values())
    return result


def plans(offers):
    old = load(files["logits"])
    return dict(
        plain={k: v["logits"] for k, v in offers.items()},
        new_prior={**old, **{k: v["logits"] for k, v in offers.items()}},
        proposal={k: dict(v["capped"], kernel="head_wmma") for k, v in offers.items()},
        keep={k: dict(load(files["capped"])[k], kernel="head_wmma") for k in offers},
    )


def freeze():
    offers = nominate()
    save(folder / "offers.json", offers)
    for name, table in plans(offers).items():
        save(folder / (name + ".json"), table)
    for key, v in offers.items():
        print(
            key,
            {
                k: (d["group_tile_m"], d["group_tile_n"], d["stage_k"])
                for k, d in v.items()
            },
        )


def compare(x, head, trial, dispatch, dims, before, after, evict, rounds):
    from .bench import ORDERS, result, sample
    from .ops import resolve

    old, new = resolve(before), resolve(after)
    cold = [[], [], []]
    warm = [[], [], []]

    def call():
        return trial(head, x, skip_gather=True)

    for j in range(-3, rounds):
        x.normal_()
        for i in ORDERS[j % len(ORDERS)]:
            dispatch.eager[dims] = new if i == 2 else old
            evict.sum()
            c = sample(call)
            w = sample(call)
            if j >= 0:
                cold[i].append(c)
                warm[i].append(w)
    return dict(cold=cold, warm=warm, summary=result(cold, warm))


def run(a):
    import torch
    import integration
    from vllm.config import VllmConfig, set_current_vllm_config
    from .cap_bench import bind, check_case, Unfused
    from .bench import prepare, confirm, SIZES

    props = torch.cuda.get_device_properties(0)
    assert props.gcnArchName.partition(":")[0] == "gfx1151"
    assert a.rounds >= 24 and a.rounds % 6 == 0
    offers = load(folder / "offers.json")
    assert offers == nominate()
    tables = plans(offers)
    for name, table in tables.items():
        assert load(folder / (name + ".json")) == table
    prior, inc = (load(files[k]) for k in ("logits", "capped"))
    meta = dict(
        arch="gfx1151",
        rounds=a.rounds,
        seed=a.seed,
        reverse=a.reverse,
        torch_version=torch.__version__,
        vllm_version=version("vllm"),
        flydsl=version("flydsl"),
        device=str(props),
        offers_sha=digest(folder / "offers.json"),
        source_sha=digest(Path(__file__)),
    )
    with (
        torch.inference_mode(),
        set_current_vllm_config(VllmConfig()),
        torch.cuda.stream(torch.cuda.Stream()),
        ExitStack() as stack,
    ):
        out = {
            stage: stack.enter_context(
                (folder / f"{stage}{int(a.reverse)}.jsonl").open("x")
            )
            for stage in stages
        }
        evict = torch.randn(64 << 20, device="cuda")
        rawlib, logits = bind("logits", integration._fp32_mm)
        caplib, caps = bind("capped", integration._plain_capped)
        a.stage = "confirm"
        a.profile = False
        try:
            for sid in sorted((127, 128), reverse=a.reverse):
                n, k = SIZES[sid]
                head, stock, trial = prepare(sid, a.seed)
                plain = Unfused(n, soft_cap=30.0)
                plain.head_dtype = torch.float32
                for m in sorted((32, 64), reverse=a.reverse):
                    key = f"gfx1151/{m}/{n}/{k}/{k}"
                    dims = (m, n, k, k)
                    info = dict(id=sid, key=key, m=m, n=n, k=k, stride=k, **meta)
                    for stage in stages[::-1] if a.reverse else stages:
                        if stage == "plain":
                            integration._capped_shapes.clear()
                            caps.eager.clear()
                            head.tp_size = 1
                            x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
                            new = tables["plain"][key]
                            data = confirm(
                                x, head, stock, trial, new, logits, evict, a, key
                            )
                            block = compare(
                                x,
                                head,
                                trial,
                                logits,
                                dims,
                                prior[key],
                                new,
                                evict,
                                a.rounds,
                            )
                            data.update(
                                stage="confirm",
                                plan_sha=digest(folder / "plain.json"),
                                previous=prior[key],
                                previous_sha=digest(files["logits"]),
                                previous_block=block,
                            )
                        else:
                            head.tp_size = 2 if n == 100512 else 1
                            nominee = "keep" if stage == "keep" else "proposal"
                            target = (
                                files["logits"]
                                if stage == "cap_only"
                                else folder / "new_prior.json"
                            )
                            data = check_case(
                                head,
                                stock,
                                plain,
                                trial,
                                logits,
                                caps,
                                key,
                                tables[nominee],
                                load(target),
                                evict,
                                a,
                                None if stage == "keep" else inc[key],
                            )
                            data.update(
                                stage="capped",
                                plan_sha=digest(folder / (nominee + ".json")),
                                logits_sha=digest(target),
                                incumbent_sha=digest(files["capped"]),
                            )
                        print(
                            json.dumps(dict(**info, **data), allow_nan=False),
                            file=out[stage],
                            flush=True,
                        )
                        print(key, stage, data["passed"], flush=True)
                del head
        finally:
            integration._capped_shapes.clear()
            for name in ("logits", "capped"):
                integration._direct_ops.pop(name, None)
            del rawlib, caplib


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("freeze", "run"))
    ap.add_argument("--seed", type=int)
    ap.add_argument("--rounds", type=int, default=24)
    ap.add_argument("--reverse", action="store_true")
    a = ap.parse_args()
    if a.stage == "freeze":
        freeze()
    else:
        run(a)
