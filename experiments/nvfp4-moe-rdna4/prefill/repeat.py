"""Locate tiny replay differences after returning each route to its own slot."""

import argparse
from pathlib import Path

import torch
from common import SHAPES, append, capture, device, digest, error, load, matched_inputs
from compare import reference, replay_inputs
from confirm import decisions


def snapshot(ws, out, ids, e, down):
    # These probes use full-width, unstriped rows and one scalar per route.
    assert not (down[5] >> 18 & 511 or down[5] >> 62)
    r = ids.numel()
    assert ws["sm"].numel() == r
    rows = ws["order"][: ws["total"][2].item()].long()
    logical = ids.flatten()
    live = torch.where((logical >= 0) & (logical < e))[0]
    indices = rows.argsort()
    assert torch.equal(rows[indices], live)
    result = {
        "output": out.clone(),
        "order": rows,
        "x8": ws["x8"].view(torch.uint8).clone(),
        "sx": ws["sx"].clone(),
    }
    for name in ("mid", "sm", "mid8", "parts"):
        index = live if name == "parts" and not down[5] & (1 << 17) else indices
        tensor = ws[name]
        if name == "mid8":
            tensor = tensor.view(torch.uint8)
        result[name] = tensor[index]
    return result


def check(module, model, m, plan, offset, changed, count):
    h, i, e, top = SHAPES[model]
    case = matched_inputs(model, m, mib=1, offset=offset)
    if changed:
        case = replay_inputs(case)
    x, banks, wt, ids, act, _, _ = case
    out = torch.empty_like(x)
    cfg = module.Plan(*plan)
    ws = {
        key: torch.empty(shape, device=x.device, dtype=dtype)
        for key, shape, dtype in module._workspace_spec((m, h, e, i, top), cfg)
    }
    expected = reference(case, module)

    def run():
        module.moe_nvfp4(
            x, *banks[0], wt, ids, out=out, workspace=ws, config=cfg, activation=act
        )

    graph = capture(run)
    first = snapshot(ws, out, ids, e, plan[1])
    records = []
    for _ in range(count):
        out.fill_(float("nan"))
        for key in ("mid", "mid8", "parts", "sm"):
            ws[key].view(torch.uint8).fill_(255)
        graph.replay()
        row = {"check": error(out, expected)}
        copy = snapshot(ws, out, ids, e, plan[1])
        for name, tensor in copy.items():
            mask = tensor != first[name]
            delta = int(mask.count_nonzero().item())
            row[name] = delta
            if delta and name != "order":
                row[name + "_max"] = (
                    (tensor.float() - first[name].float()).abs().max().item()
                )
                where = mask.nonzero()[0]
                row[name + "_where"] = where.tolist()
                row[name + "_values"] = [
                    v[tuple(where)].item() for v in (tensor, first[name])
                ]
        records.append(row)
    return {
        "model": model,
        "m": m,
        "plan": plan,
        "changed": changed,
        "replays": records,
    }


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--count", type=int, default=12)
    p.add_argument("--offset", type=int, default=401)
    args = p.parse_args()
    table = decisions(args.base)
    module = load(args.source)
    assert not args.out.exists()
    append(
        args.out,
        {
            "device": device(),
            "driver": digest(__file__),
            "source": digest(args.source),
            "base": digest(args.base),
            "count": args.count,
            "offset": args.offset,
        },
    )
    for model, m in (("Qwen4", 256), ("Qwen4", 1024), ("Qwen3", 256), ("Qwen3", 512)):
        for changed in (False, True):
            plan = table[model, m][1]
            r = check(module, model, m, plan, args.offset, changed, args.count)
            append(args.out, r)
            print(
                model,
                m,
                changed,
                {
                    k: max(rec[k] for rec in r["replays"])
                    for k in (
                        "x8",
                        "sx",
                        "order",
                        "mid",
                        "sm",
                        "mid8",
                        "parts",
                        "output",
                    )
                },
                flush=True,
            )


if __name__ == "__main__":
    main()
