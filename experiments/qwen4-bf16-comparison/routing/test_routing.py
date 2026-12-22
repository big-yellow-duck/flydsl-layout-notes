"""CPU invariants for input alignment, layer ordering and tile boundaries."""

from types import SimpleNamespace as Obj

import numpy as np
import torch
from capture import Trace
from distribution import features, histogram, launches, overlap, read, schedule, summary
from pattern_check import profile_scores, shuffled_mean, top_sets


def test_shuffled_order_expectation():
    # Every ordered pair of distinct positions is equally likely after a shuffle.
    ids = np.random.default_rng(29).random((6, 40, 256)).argsort(axis=2)[:, :, :8]
    ids[1] = ids[0]
    i, j = np.where(~np.eye(len(ids), dtype=bool))
    observed = overlap(ids[i], ids[j]).mean(0)
    np.testing.assert_allclose(shuffled_mean(histogram(ids), len(ids)), observed)


def test_profile_scores():
    # Expert IDs are layer-local. Alternating two disjoint routes leaves
    # half of the assignments in each profile and none in a third one.
    a = (np.arange(40)[:, None] + np.arange(8)) % 256
    ids = np.stack([a, a + 64])
    profiles = np.stack([top_sets(histogram(ids[:1])), a + 64, a + 128])
    np.testing.assert_array_equal(profile_scores(ids, profiles), [0.5, 0.5, 0])
    np.testing.assert_array_equal(profile_scores(ids[:1], profiles), [1, 0, 0])


def test_tile_boundaries():
    for m, b in (
        (1, 1),
        (2, 8),
        (16, 8),
        (17, 16),
        (128, 16),
        (129, 64),
        (512, 64),
        (513, 64),
        (1023, 64),
        (1024, 64),
        (2048, 64),
        (2049, 128),
    ):
        assert schedule(m)[1] == b
    c = np.zeros((40, 256), np.int32)
    c[:, :8] = [896, 897, 448, 449, 512, 256, 255, 383]
    c[:, 8:104] = 128
    assert np.all(c.sum(1) == 16384)
    r = features(c, 2048)
    assert (r["hot128_experts"] == 1).all()
    assert (r["hot128_tiles"] == 8).all()
    assert (r["hot64_experts"] == 4).all()
    assert (r["hot128_routes"] == 897).all()


def test_realizable_counts():
    rows = np.tile(np.arange(8, dtype=np.uint8), (4096, 40, 1))
    a = histogram(rows)
    x = features(a, len(rows))
    assert (x["active"] == 8).all() and (x["peak"] == 4096).all()
    assert x["all_hot"].all() and np.all(x["hot128_tile_share"] == 1)
    rows = (rows + (np.arange(4096, dtype=np.uint16) * 8)[:, None, None]) % 256
    x = features(histogram(rows), 4096)
    assert (x["active"] == 256).all() and (x["peak"] == 128).all()
    assert not x["hot128_layer"].any() and (x["tile_fill"] == 1).all()


def test_trace_and_reorder(tmp_path):
    # Two input iterations with reordered requests, new prompt interleaved.
    tr = Trace("synthetic-check")
    rand = torch.Generator().manual_seed(32)
    for names, offsets, pos, tok in [
        (["b", "a"], [0, 2, 5], [0, 1, 0, 1, 2], [7, 8, 1, 2, 3]),
        (["a", "b", "c"], [0, 1, 2, 4], [3, 2, 0, 1], [4, 9, 12, 13]),
    ]:
        n = len(tok)
        b = Obj(
            num_tokens=n,
            num_tokens_after_padding=n,
            num_reqs=len(names),
            num_draft_tokens=0,
            query_start_loc_np=np.array(offsets),
            req_ids=names,
            positions=torch.tensor(pos),
            input_ids=torch.tensor(tok),
        )
        tr.prepare(b)
        for i in range(40):
            logits = torch.randn((n, 256), generator=rand)
            tr.router(logits)
            val, ix = torch.topk(logits, 8, dim=-1)
            tr.experts(i, ix, torch.softmax(val.float(), dim=-1))

    def res(p, o):
        return Obj(prompt_token_ids=p, outputs=[Obj(token_ids=o, finish_reason="stop")])

    rs = [res([1, 2, 3], [4, 5]), res([7, 8], [9, 10]), res([12, 13], [14])]
    ps = [{"input_ids": r.prompt_token_ids, "domain": "check"} for r in rs]
    data, meta = tr.finish(rs, ps, tmp_path / "case", {"kind": "test"})
    assert data["req"].tolist() == [1, 1, 0, 0, 0, 0, 1, 2, 2]
    assert meta["decode_tokens"] == 2
    assert (overlap(data["ids"], data["ids"]) == 8).all()
    df, c = launches(*read(tmp_path, "case"))
    assert c.shape == (2, 40, 256)
    assert np.array_equal(c.sum(0), histogram(data["ids"]))
    assert len(df) == 80 and df.phase.unique().tolist() == ["prefill", "mixed"]
    assert summary(df)["tokens"] == 9


def test_paired_rebin(tmp_path):
    import json

    import pandas as pd
    from pairs import produce

    orig, quant, bf16, out = [
        tmp_path / k for k in ("original", "forced-w4", "forced-bf", "summary")
    ]
    for path in (orig, quant, bf16):
        path.mkdir()
    ref = np.broadcast_to(np.arange(8, dtype=np.uint8), (7, 40, 8)).copy()
    seq = np.array([0, 0, 0, 1, 1, 0, 1])
    pos = np.array([0, 1, 2, 0, 1, 3, 2])
    tok = np.arange(len(pos))
    prompts = [
        {"uid": i, "domain": d, "input_sha256": str(i)}
        for i, d in enumerate(["coding", "general"])
    ]
    meta = {
        "kind": "main",
        "tag": "sample",
        "steps": 2,
        "tokens": 7,
        "decode_tokens": 2,
        "requests": prompts,
    }
    (orig / "sample.json").write_text(json.dumps(meta))
    np.savez(
        orig / "sample.npz",
        ids=ref,
        tok=tok,
        pos=pos,
        req=seq,
        decode=tok >= 5,
        offsets=[0, 5, 7],
    )
    order = np.array([3, 4, 6, 0, 1, 2, 5])
    plan = [dict(prompts[i], source="sample", source_request=i) for i in [1, 0]]
    for path in (quant, bf16):
        replay = ref[order].copy()
        if path == bf16:
            replay[2, 7, -1] = 200
        meta.update(
            kind="pair", tag="pair-000", steps=1, decode_tokens=0, requests=plan
        )
        (path / "pair-000.json").write_text(json.dumps(meta))
        np.savez(
            path / "pair-000.npz",
            ids=replay,
            tok=tok[order],
            pos=pos[order],
            req=1 - seq[order],
            decode=np.zeros(7, bool),
            offsets=[0, 7],
        )
    produce(orig, quant, bf16, out)
    summary = pd.read_csv(out / "overlap_by_layer.csv")
    row = summary.query(
        "comparison=='precision' and domain=='all' and phase=='decode' and layer==7"
    )
    assert row.top8_overlap.item() == 15 / 16
    assert row.same_set.item() == 0.5
    assert summary[summary.comparison == "replay"].top8_overlap.min() == 1
    with np.load(out / "rebinned_bf16.npz") as f:
        assert f["sample"][1, 7, 200] == 1
        assert f["sample"][0, 7, 200] == 0


def test_answer_phases_recomputed_positions(tmp_path, monkeypatch):
    import full_run as fr

    monkeypatch.setattr(fr, "DEST", tmp_path)
    tr = fr.LongTrace("full")
    tr.vocab = {"b": 0, "a": 1}
    prompts = [
        {"input_ids": [100, 248068], "domain": "coding", "uid": "a"},
        {"input_ids": [101, 248068], "domain": "gsm8k", "uid": "b"},
    ]
    seq = [[11, 12, 248069, 13, 14, 248046], [248069, 15, 248046]]
    outs = [
        Obj(
            prompt_token_ids=p["input_ids"],
            outputs=[Obj(token_ids=t, finish_reason="stop")],
        )
        for p, t in zip(prompts, seq)
    ]
    calls = [
        ([0, 0, 1, 1], [0, 1, 0, 1], [101, 248068, 100, 248068]),
        ([1, 0], [2, 2], [11, 248069]),
        ([1, 0], [3, 3], [12, 15]),
        ([1, 1, 1, 1, 1], [0, 1, 2, 3, 4], [100, 248068, 11, 12, 248069]),
        ([1], [5], [13]),
        ([1], [6], [14]),
    ]
    for j, (req, pos, tokens) in enumerate(calls):
        n = len(req)
        tr.steps.append(
            {
                "n": n,
                "req": np.array(req),
                "pos": np.array(pos),
                "tok": np.array(tokens),
                "ids": np.broadcast_to(np.arange(8, dtype=np.uint8), (n, 40, 8)),
                "weights": np.full((n, 40, 8), 0.125, dtype=np.float32),
            }
        )
        tr.total += n
        tr.nsteps += 1
        if j == 1:
            tr.spill()
    tr.finalize(outs, prompts, {})
    meta, x = read(tmp_path, "full")
    assert fr.LIMIT == fr.MODE["max_tokens"] == 65536
    assert meta["repeated_inputs"] == 4
    assert meta["phase_counts"] == {
        "prefill": 4,
        "reasoning": 2,
        "delimiter": 2,
        "answer": 3,
        "no_delimiter": 0,
    }
    assert x["tok"][x["phase"] == 3].tolist() == [15, 13, 14]
    assert (x["tok"][x["phase"] == 2] == 248069).all()


def test_prefix_boundaries():
    import pandas as pd
    from full_analysis import prefix_coverage

    # One exactly 192-token response, one with </think> at output index 191
    # and one that never generated a close. EOS has no routed input.
    r = pd.DataFrame(
        {
            "domain": ["coding", "gsm8k", "general"],
            "finish": ["stop", "stop", "length"],
            "output_tokens": [192, 195, 65536],
            "close_index": [187, 191, None],
            "answer_inputs": [3, 2, 0],
            "reasoning_inputs": [187, 191, 0],
        }
    )
    d = prefix_coverage(r)
    early = d[(d.domain == "all") & (d.cap == 192)].iloc[0]
    assert early.eos == 1 and early.close_sampled == 2 and early.answer_observed == 1
    assert early.answer_inputs == 3 and early.answer_retained == 0.6
    assert early.all_decode_inputs == 191 * 3
    late = d[(d.domain == "all") & (d.cap == 65536)].iloc[0]
    assert late.eos == 2 and late.answer_inputs == 5 and late.decode_retained == 1


def test_long_replay_excludes_recomputes(tmp_path):
    import hashlib
    import json

    from pairs import phase_masks, read_replay
    from run import replay_groups

    source = tmp_path / "obs"
    pair = tmp_path / "pair"
    source.mkdir()
    pair.mkdir()
    toks = np.arange(14, dtype=np.int32)
    seqs = [toks[:10], toks[10:]]
    reqs = [
        {
            "uid": f"test-{j}",
            "domain": "coding",
            "prompt_tokens": 1,
            "input_sha256": hashlib.sha256(x.tobytes()).hexdigest(),
        }
        for j, x in enumerate(seqs)
    ]
    meta = {"kind": "full", "tag": "test", "requests": reqs}
    (source / "test.json").write_text(json.dumps(meta))
    ref = {
        "req": np.array([0] * 13 + [1] * 4),
        "tok": np.r_[toks[:3], toks],
        "pos": np.r_[0:3, 0:10, 0:4],
        "repeat": np.array([False] * 3 + [True] * 3 + [False] * 11),
        "phase": np.array([0, 1, 2, 0, 1, 2] + [3] * 7 + [0, 1, 2, 3]),
        "ids": np.zeros((17, 40, 8), np.uint8),
    }
    ref["decode"] = ref["pos"] > 0
    np.savez(source / "test.npz", **ref)
    blocks = list(replay_groups([meta], source, 8, 2))
    assert len(blocks) == 2
    for j, b in enumerate(blocks):
        assert b["prompts"][0]["input_ids"] == seqs[j].tolist()
        n = len(seqs[j])
        offset = [0, 8, 10] if j == 0 else [0, n]
        path = pair / b["tag"]
        path.with_suffix(".json").write_text(
            json.dumps(
                {
                    "kind": "pair",
                    "steps": len(offset) - 1,
                    "requests": [
                        dict(b["prompts"][0], input_sha256=reqs[j]["input_sha256"])
                    ],
                    "tokens": n,
                    "decode_tokens": 0,
                }
            )
        )
        np.savez(
            path.with_suffix(".npz"),
            req=np.zeros(n, np.int32),
            ids=np.broadcast_to(seqs[j].astype(np.uint8)[:, None, None], (n, 40, 8)),
            tok=seqs[j],
            pos=np.arange(n),
            offsets=offset,
        )
    read_replay(pair, {"test": (meta, ref)})
    assert np.array_equal(ref["pair"][:, 0, 0], ref["tok"])
    masks = dict(phase_masks(ref))
    assert masks["answer"].sum() == 8 and masks["decode"].sum() == 12
    assert masks["prefill"].sum() == 2


def test_phase_windows_and_load_histogram():
    import pandas as pd
    from loads import compact
    from phase_profiles import decode_sample

    sample = [
        (
            {"uid": str(j)},
            {
                "reasoning": np.tile(np.arange(8, dtype=np.uint8), (j + 1, 40, 1)),
                "answer": np.tile(
                    np.arange(j * 8, j * 8 + 8, dtype=np.uint8), (j + 3, 40, 1)
                ),
            },
        )
        for j in range(8)
    ]
    thought, answer = decode_sample(sample, 8, "test", np.random.default_rng(3), 5)
    assert thought["peak_p50"] == 8 and thought["active_p50"] == 8
    assert answer["peak_p50"] == 1 and answer["active_p50"] == 64
    data = pd.DataFrame(
        {
            "kind": "full",
            "phase": "decode",
            "bucket": "5-8",
            "rows": 8,
            "activations": [0, 8],
            "cells": [248 * 40, 8 * 40],
        }
    )
    h = compact(data)
    assert h.tokens.tolist() == [8, 8] and h.steps.tolist() == [1, 1]
    assert h.tile_share.tolist() == [0, 1] and h.route_share.tolist() == [0, 1]


def test_pack_large_count():
    from render_curve import pack

    for n, width in [(65535, 2), (65536, 4), (1000000, 4)]:
        x = np.zeros((40, 256), np.int64)
        x[:, :8] = n
        other = x.copy()
        other[:, 0] -= 1
        other[:, 10] += 1
        packed = pack(x, [other, np.roll(x, 1, axis=1)])
        assert packed["tokens"] == n and packed["width"] == width
        assert packed["diffs"] == [1, 4]


def test_bf16_rebin_at_hot_threshold():
    from pairs import compare_calls, step_counts, step_keys

    ids = np.broadcast_to(np.arange(8, dtype=np.uint8), (8192, 40, 8)).copy()
    ids[897:, 0, 0] = 9
    other = ids.copy()
    other[896, 0, 0] = 9
    data = {"offsets": np.array([0, len(ids)]), "decode": np.zeros(len(ids), bool)}
    key = step_keys({"tag": "long", "kind": "full"}, data)
    a, b = (step_counts(x, data["offsets"]) for x in (ids, other))
    frame = compare_calls(key, a, b, "precision")
    assert frame.flipped_hot_experts.sum() == 1
    assert frame.hot_tiles_a.sum() - frame.hot_tiles_b.sum() == 8
    assert frame.tv.sum() == 1 / (8192 * 8)
    assert frame.branch.tolist() == ["valid128"] * 40


def test_recount_handles_layer_local_ids():
    import pytest
    from verify_study import verify_steps

    ids = np.broadcast_to(np.arange(8, dtype=np.uint8), (7, 40, 8)).copy()
    ids[1:5, 16, 0] = 196
    expected = np.stack([histogram(a) for a in np.split(ids, [2, 3])])
    offsets = np.array([0, 2, 3, 7])
    verify_steps(ids, offsets, expected)
    altered = ids.copy()
    altered[2, 16, 0] = 92
    with pytest.raises(AssertionError):
        verify_steps(altered, offsets, expected)


def test_queue_stage_with_new_requests():
    from full_analysis import per_launch, queue_summary

    q = {"kind": "full", "tag": "queue", "config": {"seqs": 2}, "requests": [{}] * 4}
    x = {
        "ids": np.broadcast_to(np.arange(8, dtype=np.uint8), (11, 40, 8)),
        "offsets": np.array([0, 2, 4, 6, 8, 10, 11]),
        "req": np.array([1, 0, 0, 1, 2, 0, 0, 2, 3, 2, 3]),
        "domain": np.full(11, "coding"),
        "phase": np.array([0, 0, 1, 1, 0, 3, 3, 1, 0, 3, 3]),
        "repeat": np.zeros(11, dtype=bool),
    }
    x["decode"] = x["phase"] > 0
    df, _ = per_launch(q, x)
    steps = df[df.layer == 0]
    assert steps.begun.tolist() == [2, 2, 3, 3, 4, 4]
    assert (
        steps.queue_stage.tolist()
        == ["initial"] * 2 + ["rolling"] * 2 + ["all_admitted"] * 2
    )
    st = queue_summary(df)
    rolling = st[(st.tag == "all") & (st.queue_stage == "rolling")].iloc[0]
    assert (
        rolling.steps == 1
        and rolling.answer_fraction == 0.5
        and rolling.active_p50 == 8
    )
