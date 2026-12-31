"""Compare full logits on identical prefixes through stock, eager and captured paths.

Temporarily replace sampled IDs in this in-process test only. Record logits before
the sampler, and verify the model actually receives each requested previous ID.
The control archive stays local and is never packaged in the worker.
"""

import argparse, csv, hashlib, json, subprocess
from pathlib import Path
from unittest.mock import patch
import torch
from request_ids import public_ids
import torch.nn.functional as F
from safetensors.torch import save_file, load_file
from vllm import SamplingParams
from vllm.sampling_params import RequestOutputKind
from vllm.v1.worker.gpu.sample.sampler import Sampler

from model_factory import build

LAB = Path(__file__).resolve().parent
RUNS = LAB / "runs"
REV = "a9c3784937b11c88f1732c87bed6d3f363bdd76d"


def passages(tokenizer):
    corpus = []
    for name in (
        "docs/getting_started/quickstart.md",
        "docs/design/paged_attention.md",
        "docs/configuration/optimization.md",
        "vllm/v1/core/sched/scheduler.py",
        "vllm/sampling_params.py",
    ):
        raw = subprocess.check_output(
            [
                "git",
                "-C",
                str(LAB.parents[1] / "vllm-rdna3-nvfp4"),
                "show",
                REV + ":" + name,
            ]
        )
        ids = tokenizer.encode(raw.decode(), add_special_tokens=False)
        for start in (198, 512, 885, 1345):
            assert len(ids) >= start + 96
            corpus.append(ids[start : start + 96])
    return [corpus[4 * i + j] for j in range(4) for i in range(5)]


def suites(tokenizer, solo, include_ids):
    docs = passages(tokenizer)
    offset = 0
    for b in (1, 2, 4, 8):
        chunk = docs[offset : offset + b]
        offset += b
        yield "text_" + str(b), [q[:64] for q in chunk], [q[64:] for q in chunk]
        if b == 8 and solo:
            for i, q in enumerate(chunk):
                yield "single_" + str(i), [q[:64]], [q[64:]]
    yield "piece_1", [docs[-1][:16]], [docs[-1][16:48]]
    if include_ids:
        for b, n in (
            (1, 512),
            (2, 512),
            (4, 512),
            (8, 512),
            (1, 16),
            (1, 2048),
            (1, 8192),
        ):
            pred = json.loads((RUNS / "model_stock" / f"b{b}_n{n}.json").read_text())
            # The b2, b4 and b8 profiles each use a range of equal-width
            # decimal IDs. Their lexical output order is the enqueue order.
            assert len(pred) == b and all(len(row) == 18 for row in pred)
            prompts = [
                [(101 + i * 197 + r * 7) % 18000 + 32 for r in range(n)]
                for i in range(b)
            ]
            yield f"ids_{b}_{n}", prompts, pred


def capture(llm, prompts, targets):
    assert llm.reset_prefix_cache()
    steps = len(targets[0])
    assert all(len(q) == steps for q in targets)
    ids = list(
        llm.enqueue(
            [dict(prompt_token_ids=x) for x in prompts],
            SamplingParams(
                temperature=0,
                ignore_eos=True,
                max_tokens=steps,
                output_kind=RequestOutputKind.FINAL_ONLY,
                detokenize=False,
            ),
            use_tqdm=False,
        )
    )
    assert len(set(ids)) == len(prompts) == len(targets)
    logits = [[] for _ in ids]
    orig = Sampler.__call__

    def forced(sampler, raw, input_batch):
        assert input_batch.num_reqs == len(ids) == raw.shape[0]
        seen = input_batch.input_ids[input_batch.logits_indices].tolist()
        positions = input_batch.positions[input_batch.logits_indices].tolist()
        refs = []
        for i, key in enumerate(input_batch.req_ids):
            (index,) = [
                j for j, r in enumerate(ids) if key == r or key.startswith(r + "-")
            ]
            seq = logits[index]
            t = len(seq)
            # The sampler also runs on a partial prefill. vLLM discards
            # that row. Never count or force a token for it.
            pos = positions[i]
            if pos < len(prompts[index]) - 1:
                assert not t and 0 <= pos and seen[i] == prompts[index][pos]
                refs.append(None)
                continue
            assert pos == len(prompts[index]) - 1 + t, (key, t, pos)
            expected = targets[index][t - 1] if t else prompts[index][-1]
            assert seen[i] == expected, (key, t, seen[i], expected)
            seq.append(raw[i].detach().to(device="cpu", copy=True))
            refs.append(targets[index][t])
        result = orig(sampler, raw, input_batch)
        y = result.sampled_token_ids
        assert y.numel() == len(refs)
        sampled = result.num_sampled.tolist()
        assert sampled == [int(token is not None) for token in refs], (refs, sampled)
        for i, token in enumerate(refs):
            if token is not None:
                y.view(-1)[i] = token
        return result

    returned = {}
    engine = llm.llm_engine
    public = public_ids(engine, ids)
    with patch.object(Sampler, "__call__", forced):
        while engine.has_unfinished_requests():
            for resp in engine.step():
                if resp.finished:
                    returned[resp.request_id] = list(resp.outputs[0].token_ids)
    assert len(returned) == len(ids) and [returned[k] for k in public] == targets
    assert all(len(s) == steps for s in logits)
    return torch.stack([torch.stack(q) for q in logits])


def compare(tag, reference, candidate, prompts, targets):
    assert reference.shape == candidate.shape and reference.dtype == candidate.dtype
    b, t, n = reference.shape
    assert len(prompts) == b and len(targets[0]) == t
    for i in range(b):
        x, y = reference[i].double(), candidate[i].double()
        assert torch.isfinite(x).all() and torch.isfinite(y).all()
        lp, lq = F.log_softmax(x, -1), F.log_softmax(y, -1)
        gold = torch.tensor(targets[i], dtype=torch.long)
        p = lp.exp()
        kl = (p * (lp - lq)).sum(-1)
        tv = (p - lq.exp()).abs().sum(-1) * 0.5
        diff = (x - y).norm(dim=-1) / x.norm(dim=-1)
        # Use the same tie rule on both sides. topk may permute BF16 ties.
        top = lp.topk(2).values
        ix, iy = lp.argmax(1), lq.argmax(1)
        for j in range(t):
            k = ix[j].item()
            h = iy[j].item()
            yield dict(
                suite=tag,
                seq=i,
                step=j,
                b=b,
                prompt_tokens=len(prompts[i]),
                vocab=n,
                match=int(k == h),
                stock_hit=int(k == int(gold[j])),
                test_hit=int(h == int(gold[j])),
                stock_top=k,
                test_top=h,
                stock_top_prob=float(p[j, k]),
                stock_margin=float(top[j, 0] - top[j, 1]),
                test_margin=float(lq[j, h] - lq[j, k]),
                stock_nll=float(-lp[j, gold[j]]),
                test_nll=float(-lq[j, gold[j]]),
                top_regret=float(lp[j, k] - lp[j, h]),
                kl=float(kl[j]),
                tv=float(tv[j]),
                rel_l2=float(diff[j]),
            )


def restrict(mode):
    import integration
    from integration import gdn

    if mode == "all":
        return
    original = integration._plans

    def plans(arch, *, source="vllm"):
        g, e = original(arch, source=source)

        def keep(key):
            m, n, k, p = key
            if mode == "head":
                return n == 248320
            if mode == "body":
                return n != 248320
            if mode == "gdn":
                return n in (12288, 64) and k == 2048
            if mode == "qsa":
                return n in (9216, 640) and k == 2048
            return True

        return (
            {k: v for k, v in g.items() if keep(k) and mode != "eager"},
            {k: v for k, v in e.items() if keep(k) and mode != "graph"},
        )

    integration._plans = plans
    gdn.plans = lambda *args, **kwargs: {}


def fingerprint(prompts, targets):
    return hashlib.sha256(json.dumps([prompts, targets]).encode()).hexdigest()


def run(args):
    torch.set_num_threads(4)
    path = RUNS / args.name
    path.mkdir(exist_ok=True)
    if args.mode != "stock":
        restrict(args.mode)
    llm = build(args.mode != "stock")
    tokenizer = llm.get_tokenizer()
    print("QA", args)
    recs = []
    for tag, p, t in suites(tokenizer, args.solo, args.ids):
        signature = fingerprint(p, t)
        y = capture(llm, p, t)
        if args.save:
            save_file({"logits": y}, str(path / (tag + ".safetensors")))
        (path / (tag + ".sha256")).write_text(signature + "\n")
        if args.reference:
            ref = RUNS / args.reference
            assert (ref / (tag + ".sha256")).read_text().strip() == signature
            x = load_file(str(ref / (tag + ".safetensors")))["logits"]
        elif tag.startswith("single_"):
            z = int(tag.split("_")[-1])
            x = load_file(str(path / "text_8.safetensors"))["logits"][z : z + 1]
        else:
            x = y
        rows = list(compare(tag, x, y, p, t))
        recs.extend(rows)
        print(
            "QA",
            tag,
            y.shape,
            y.dtype,
            sum(r["match"] for r in rows),
            len(rows),
            sum(r["kl"] for r in rows) / len(rows),
        )
        del x, y
    with (path / "quality.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(recs[0]))
        writer.writeheader()
        writer.writerows(recs)
    if args.mode != "stock":
        state = llm.collective_rpc("rdna_dispatch_state")[0]
        assert state.get("vllm") and not any(v["missed"] for v in state.values())
        (path / "dispatch.json").write_text(json.dumps(state, indent=2))
    llm.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument(
        "--mode",
        default="stock",
        choices=[
            "stock",
            "all",
            "independent",
            "head",
            "body",
            "gdn",
            "qsa",
            "graph",
            "eager",
        ],
    )
    ap.add_argument("--reference")
    ap.add_argument("--ids", action="store_true")
    ap.add_argument("--solo", action="store_true")
    ap.add_argument("--save", action="store_true")
    opts = ap.parse_args()
    if opts.solo and not opts.save:
        ap.error("--solo requires --save")
    if not opts.save and not opts.reference:
        ap.error("Specify --save or --reference")
    with torch.inference_mode():
        run(opts)
