"""Exercise the real worker, rank-local head and soft-cap boundaries on a GPU."""

import argparse
from unittest.mock import patch
import torch
from vllm.config import VllmConfig, set_current_vllm_config
import integration
from .bench import prepare
from .search import SIZES


def compare(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype == torch.float32
    rel = float((a - b).norm() / a.norm())
    assert rel < 2e-5, rel
    return rel


def test(worker, dims, compile_model):
    m, n, k, s = dims
    sid = next(i for i, v in SIZES.items() if v == (n, k))
    assert s == k
    head, stock, trial = prepare(sid, 734171)
    for p in (stock, trial):
        p.org_vocab_size = n - 11
    x = torch.randn(m, k, device=head.weight.device, dtype=torch.bfloat16)
    table = worker._rdna_dispatch["capped"].eager
    fn, cfg = table[dims]
    calls = []

    def capture(a, b, c):
        calls.append(True)
        return fn(a, b, c)

    table[dims] = capture, cfg
    results = {}

    def run(label, enabled, hidden=x, **kwargs):
        calls.clear()
        ref = stock(head, hidden, **kwargs)
        y = trial(head, hidden, **kwargs)
        results[label] = compare(ref, y)
        assert len(calls) == int(enabled), (label, calls)
        return y

    try:
        assert run("one_rank", True).size(1) == n - 11
        assert run("one_rank_skip", True, skip_gather=True).size(1) == n
        assert run("three_dim", False, x.view(1, m, k)).size() == (1, m, n - 11)
        run("bias", False, embedding_bias=torch.randn(n, device=x.device))
        # These inputs hit the shape lookup but must leave the kernel path.
        run(
            "unaligned",
            False,
            torch.empty(m * k + 1, device=x.device, dtype=x.dtype)[1:]
            .view(m, k)
            .normal_(),
        )
        run(
            "strided",
            False,
            torch.randn(m, k + 8, dtype=x.dtype, device=x.device)[:, :k],
        )
        run("unseen", False, torch.randn(13, k, dtype=x.dtype, device=x.device))
        for p in (stock, trial):
            p.scale = 0.4
        run("scale", False)
        for p in (stock, trial):
            p.scale = 1.0
            p.soft_cap = 50.0
        run("different_cap", False)
        for p in (stock, trial):
            p.soft_cap = None
        run("plain", False)
        for p in (stock, trial):
            p.soft_cap = 30.0
        calls.clear()
        results["apply_head"] = compare(
            stock._apply_head(head, x, None), trial._apply_head(head, x, None)
        )
        assert not calls
        head.tp_size = 2
        assert run("two_rank_skip", True, skip_gather=True).size(1) == n
        for p in (stock, trial):
            p.org_vocab_size = 2 * n - 11

        def gather(v):
            return torch.cat((v, v), dim=-1)

        with (
            patch.object(stock, "_gather_logits", side_effect=gather) as ctrl,
            patch.object(trial, "_gather_logits", side_effect=gather) as opt,
        ):
            assert run("mock_gather", False).size(1) == 2 * n - 11
            ctrl.assert_called_once()
            opt.assert_called_once()
        head.tp_size = 1
        for p in (stock, trial):
            p.org_vocab_size = n - 11
        calls.clear()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            y = trial(head, x)
        x.normal_()
        y.fill_(float("nan"))
        graph.replay()
        results["graph_fallback"] = compare(stock(head, x), y)
        assert not calls
        del y, graph
        if compile_model:
            compiled = torch.compile(
                trial, dynamic=True, fullgraph=True, backend="aot_eager"
            )
            results["compiled"] = compare(stock(head, x), compiled(head, x))
            assert not calls
        for p in (stock, trial):
            p.logits_as_input = True
        scores = torch.randn(3, n, device=x.device)
        clone = scores.clone()
        run("scores", False, scores)
        assert torch.equal(clone, scores)
    finally:
        table[dims] = fn, cfg
    print(dims, len(results), "checks", max(results.values()), flush=True)


def main(a):
    worker = integration.RDNAWorker()
    worker.vllm_config = VllmConfig()
    worker.device = torch.device("cuda", torch.cuda.current_device())
    with (
        torch.inference_mode(),
        set_current_vllm_config(worker.vllm_config),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        worker.init_worker_extension()
        try:
            assert integration._capped_shapes
            chosen = {}
            for dims in sorted(integration._capped_shapes):
                chosen.setdefault(dims[1:3], dims)
            for j, dims in enumerate(chosen.values()):
                test(worker, dims, a.compile and j == 0)
        finally:
            worker.destroy_worker_extension()
        assert not integration._capped_shapes and not integration._direct_ops


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compile", action="store_true")
    main(p.parse_args())
