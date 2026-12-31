"""Compare packed candidates that passed both stock tests to qualifying incumbents."""

from types import SimpleNamespace
import json, sys
from plans import runs, dump, rows
from review import pair


def contenders():
    hq = dict(plan="p0heads_final", runs=["hq_a", "hq_b"], mode="eager")
    hp = dict(plan="packs_head", runs=["hp_a", "hp_b"], mode="eager")
    a, b = [
        {r["key"]: r for r in pair(g) if r["status"] == "selected"} for g in (hq, hp)
    ]
    ids = sorted(key for key in a.keys() & b.keys() if a[key]["spec"] != b[key]["spec"])
    dump("head_prior", {key: json.loads(a[key]["spec"]) for key in ids})
    dump("head_next", {key: json.loads(b[key]["spec"]) for key in ids})
    print("disjoint", len(b.keys() - a.keys()), "compare", len(ids))


def benchmark(
    tag,
    seed,
    reverse,
    *,
    prior_name="head_prior",
    next_name="head_next",
    ms=range(1, 9),
    no_cast=False,
):
    from integration import Dispatcher, bench_heads
    import torch

    prior = json.loads((runs / (prior_name + ".json")).read_text())
    if not prior:
        (runs / (tag + ".jsonl")).write_text("")
        return
    old_bench = bench_heads.bench

    def challenge(head, processor, x, spec, resolve, stock, evict, args):
        w = head.weight
        n, k = w.shape
        dims = len(x), n, k, w.stride(0)
        key = "gfx1151/" + "/".join(map(str, dims))
        previous = prior[key]
        control = Dispatcher(
            x.device,
            stock,
            {},
            {dims: resolve(previous)},
            capturing=torch.cuda.is_current_stream_capturing,
            in_forward=lambda: False,
        )
        result = old_bench(head, processor, x, spec, resolve, control, evict, args)
        result["incumbent"] = previous
        return result

    bench_heads.bench = challenge
    args = SimpleNamespace(
        out=runs / (tag + ".jsonl"),
        plan=runs / (next_name + ".json"),
        ids=None,
        ms=ms,
        no_cast=no_cast,
        parts=1,
        part=0,
        rounds=24,
        eviction="read",
        seed=seed,
        reverse=reverse,
    )
    from vllm.config import VllmConfig, set_current_vllm_config

    with set_current_vllm_config(VllmConfig()):
        bench_heads.run(args)


def preferred():
    old = json.loads((runs / "head_prior.json").read_text())
    nxt = json.loads((runs / "head_next.json").read_text())
    trials = [{r["key"]: r for r in rows([name])} for name in ("hc_a", "hc_b")]
    assert all(set(x) == set(old) for x in trials)
    allowed = set()

    def won(row):
        return all(
            v["min_saved_pct"] >= max(1.0, 2 * v["drift_pct"])
            and min(v["wins"]) >= 0.75 * row["rounds"]
            for v in row["summary"].values()
        )

    for k in old:
        a, b = [x[k] for x in trials]
        assert (
            a["seed"] != b["seed"]
            and a["incumbent"] == b["incumbent"] == old[k]
            and a["spec"] == b["spec"] == nxt[k]
        )
        if won(a) and won(b):
            allowed.add(k)
    return allowed


if __name__ == "__main__":
    if len(sys.argv) == 1:
        contenders()
    else:
        benchmark(sys.argv[1], int(sys.argv[2]), "--reverse" in sys.argv)
