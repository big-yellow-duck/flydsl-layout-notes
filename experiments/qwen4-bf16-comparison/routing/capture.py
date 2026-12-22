"""Capture the actual batch boundaries and top-k tensors delivered to TritonExperts."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

LAYERS = 40
E = 256
TOPK = 8


class Trace:
    def __init__(self, tag):
        self.tag = tag
        self.start = time.time()
        self.step = None
        self.steps = []
        self.vocab = {}
        self.checks = {
            "router_rows": 0,
            "boundary_ties": 0,
            "weight_error": 0.0,
            "sum_error": 0.0,
        }
        self.last_print = time.time()

    def prepare(self, b):
        assert self.step is None
        n = b.num_tokens
        assert b.num_tokens_after_padding == n and b.num_draft_tokens == 0
        offsets = b.query_start_loc_np[: b.num_reqs + 1].copy()
        assert len(b.req_ids) == b.num_reqs and offsets[0] == 0 and offsets[-1] == n
        idx = [self.vocab.setdefault(k, len(self.vocab)) for k in b.req_ids]
        self.step = {
            "n": n,
            "req": np.repeat(np.array(idx, np.int32), np.diff(offsets)),
            "pos": b.positions[:n].int().cpu().numpy().copy(),
            "tok": b.input_ids[:n].int().cpu().numpy().copy(),
        }
        self.samples = np.linspace(0, n - 1, min(64, n), dtype=np.int64)
        self.sample_ids = torch.as_tensor(self.samples, device=b.positions.device)
        self.ids = []
        self.weights = []
        self.logits = []

    def router(self, x):
        assert x.shape == (self.step["n"], E)
        assert len(self.ids) == len(self.logits)
        self.logits.append(torch.index_select(x, 0, self.sample_ids))

    def experts(self, i, ids, weights):
        assert len(self.ids) == i and len(self.logits) == i + 1
        assert ids.shape == weights.shape == (self.step["n"], TOPK)
        self.ids.append(ids.clone())
        self.weights.append(weights.clone())
        if i == LAYERS - 1:
            self.flush()

    def flush(self):
        ids = torch.stack(self.ids, dim=1).cpu().numpy()
        weights = torch.stack(self.weights, dim=1).float().cpu().numpy()
        assert ids.min() >= 0 and ids.max() < E
        assert (np.diff(np.sort(ids, axis=2), axis=2) > 0).all()
        assert np.isfinite(weights).all() and weights.min() >= 0
        err = float(abs(weights.sum(axis=-1) - 1).max())
        self.checks["sum_error"] = max(err, self.checks["sum_error"])
        assert err < 1.0e-4, err
        # Independently check the delivered IDs against the incoming router
        # logits. Accept either choice of expert at a tie for the 8th score.
        x = torch.stack(self.logits, dim=1).float().cpu().numpy()
        assert np.isfinite(x).all()
        sampled = ids[self.samples]
        selected = np.take_along_axis(x, sampled, axis=-1)
        np.put_along_axis(x, sampled, -np.inf, axis=-1)
        margin = selected.min(axis=-1) - x.max(axis=-1)
        assert margin.min() >= -2.0e-6, (margin.min(), np.sum(margin < 0))
        p = np.exp(selected - selected.max(axis=-1, keepdims=True))
        p = p / p.sum(axis=-1, keepdims=True)
        delta = float(np.max(abs(p - weights[self.samples])))
        assert delta < 2.0e-5, (delta, p[0, 0], weights[self.samples[0], 0])
        self.checks["router_rows"] += int(margin.size)
        self.checks["boundary_ties"] += int((margin == 0).sum())
        self.checks["weight_error"] = max(delta, self.checks["weight_error"])
        self.steps.append(dict(**self.step, ids=ids.astype(np.uint8), weights=weights))
        self.step = None
        self.logits = self.ids = self.weights = None
        if len(self.steps) == 1 or time.time() - self.last_print > 45:
            print(
                "Trace",
                self.tag,
                "step",
                len(self.steps),
                "M",
                len(ids),
                "tokens",
                sum(s["n"] for s in self.steps),
                "elapsed",
                round(time.time() - self.start, 2),
                flush=True,
            )
            self.last_print = time.time()

    def finish(self, results, prompts, path, meta):
        assert self.step is None and len(results) == len(prompts) == len(self.vocab)
        data = {
            k: np.concatenate([s[k] for s in self.steps], axis=0)
            for k in ("tok", "pos", "ids", "weights", "req")
        }
        data["offsets"] = np.cumsum([0] + [s["n"] for s in self.steps], dtype=np.int64)
        # Validate request identity from the entire input sequence, even
        # when vLLM adds a nonce to the external request ID or reorders rows.
        actual = {}
        for key, i in self.vocab.items():
            mask = data["req"] == i
            assert np.array_equal(data["pos"][mask], np.arange(mask.sum())), (
                key,
                mask.sum(),
            )
            signature = data["tok"][mask].tobytes()
            actual.setdefault(signature, []).append(i)
        remap = np.full(len(prompts), -1, dtype=np.int32)
        info = []
        for j, (p, r) in enumerate(zip(prompts, results)):
            assert list(r.prompt_token_ids) == p["input_ids"]
            out = r.outputs[0]
            tokens = list(out.token_ids)
            assert tokens
            full = np.array(p["input_ids"] + tokens[:-1], dtype=np.int32)
            matches = actual.get(full.tobytes(), [])
            assert len(matches) == 1, (
                j,
                r.request_id,
                list(self.vocab)[:4],
                len(full),
                len(matches),
            )
            remap[matches.pop()] = j
            item = {k: v for k, v in p.items() if k != "input_ids"}
            info.append(
                dict(
                    **item,
                    prompt_tokens=len(p["input_ids"]),
                    output_tokens=len(tokens),
                    last_token=tokens[-1],
                    finish=out.finish_reason,
                    input_sha256=hashlib.sha256(full.tobytes()).hexdigest(),
                )
            )
        assert (remap >= 0).all()
        data["req"] = remap[data["req"]]
        data["decode"] = (
            data["pos"] >= np.array([p["prompt_tokens"] for p in info])[data["req"]]
        )
        assert data["ids"].shape == (len(data["tok"]), LAYERS, TOPK)
        assert len(data["tok"]) == sum(
            p["prompt_tokens"] + p["output_tokens"] - 1 for p in info
        )
        report = dict(
            tag=self.tag,
            requests=info,
            checks=self.checks,
            tokens=len(data["tok"]),
            decode_tokens=int(data["decode"].sum()),
            steps=len(self.steps),
            **meta,
        )
        print(
            "Verified",
            self.tag,
            "N",
            len(info),
            "tokens",
            report["tokens"],
            "decode",
            report["decode_tokens"],
            "calls",
            len(self.steps) * LAYERS,
            self.checks,
            flush=True,
        )
        if path:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part.npz")
            np.savez_compressed(tmp, **data)
            tmp.replace(path.with_suffix(".npz"))
            tmp = path.with_suffix(".part.json")
            tmp.write_text(json.dumps(report, indent=2) + "\n")
            tmp.replace(path.with_suffix(".json"))
        return data, report
