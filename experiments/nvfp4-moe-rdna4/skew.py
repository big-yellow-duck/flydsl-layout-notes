"""Exercise every selected kernel on non-power-of-two batches and skewed routing."""

import argparse
from pathlib import Path

import torch
from common import MOE, SHAPES, append, capture, device, digest, error, inputs, lesson
from edges import poison
from tune import rows


def check(selector, oracle, model, size, repeats):
    # One and two have no larger integer in their nearest-size bucket.
    m = size + (1 if size >= 4 else 0)
    h, i, e, slots = SHAPES[model]
    shape = m, h, e, i, slots
    preset = selector.select_config(*shape)
    assert preset == f"{model}-m{size}"
    x, banks, w, ids, act, _, seed = inputs(model, m, mib=1, offset=200000)
    assert len(banks) == 1
    args = (x, *banks[0], w, ids)
    target = torch.empty_like(x)
    ws = {
        key: torch.empty(dims, device=x.device, dtype=dt)
        for key, dims, dt in selector._workspace_spec(shape)
    }

    def run():
        return selector.moe_nvfp4(*args, out=target, workspace=ws, activation=act)

    graph = capture(run)
    checks = {}
    stability = {}

    def replay(tag):
        poison(ws)
        target.fill_(float("nan"))
        graph.replay()
        if tag == "all_invalid":
            assert torch.count_nonzero(target) == 0
            checks[tag] = True
        else:
            expected = oracle.reference(*args, activation=act)
            checks[tag] = error(target, expected)

        # A late write to shared memory can cause an intermittent failure
        # even with identical inputs. Compare every element on every replay.
        first = target.clone()
        different = 0
        largest = 0.0
        for j in range(repeats - 1):
            if j % 2 == 0:
                poison(ws)
                target.fill_(float("nan"))
            graph.replay()
            if not torch.equal(target, first):
                if tag == "all_invalid":
                    raise AssertionError("All-invalid replay changed")
                diff = error(target, expected)
                different += 1
                largest = max(largest, diff["max_abs"])
        stability[tag] = {"changed": different, "max_abs_if_changed": largest}

    # The first expert is heavily loaded, with a long tail of small experts.
    ids[::2, : slots // 2] = 0
    ids[:, 1] = ids[:, 0]
    w[::3, 1].neg_()
    ids[::3, -1] = e
    ids[1::3, 0] = -4
    if m > 1:
        x[-1].zero_()
    replay("skew")
    ids.fill_(e - 1)
    x.neg_()
    replay("one_expert")
    ids.fill_(e)
    ids[:, ::2] = -1
    replay("all_invalid")
    ids[:, 0] = 1
    replay("one_live_slot")
    return {
        "model": model,
        "m": m,
        "preset": preset,
        "seed": seed,
        "checks": checks,
        "stability": stability,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--lessons", type=Path, default=MOE)
    parser.add_argument("--models", nargs="+", default=list(SHAPES))
    parser.add_argument(
        "--ms", type=int, nargs="+", default=[1 << j for j in range(14)]
    )
    parser.add_argument("--repeats", type=int, default=12)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    selector = lesson(args.lessons, 8)
    oracle = lesson(MOE, 4)
    header = {
        "device": device(),
        "repeats": args.repeats,
        "source": digest(selector.__file__),
        "oracle": digest(oracle.__file__),
        "driver": digest(__file__),
    }
    done = set()
    if args.out.exists():
        data = rows(args.out)
        assert next(data) == header
        done = {r["preset"] for r in data}
    else:
        append(args.out, header)
    for model in args.models:
        for size in args.ms:
            if f"{model}-m{size}" in done:
                continue
            record = check(selector, oracle, model, size, args.repeats)
            append(args.out, record)
            print(record["preset"], record["m"], "pass", flush=True)


if __name__ == "__main__":
    main()
