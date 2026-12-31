"""Replay the rare stock-confidence reversal using independently captured decode masks.

Each run holds the common worker prefill and the actual archived greedy prefix
fixed. Diagnose the propagation of changing the enabled projection families in
the FULL decode graph. Compare both the first disagreement and every logit.
"""

import argparse
import csv
import json
import torch
from safetensors.torch import load_file
from graph_dual import Session, ROOT
from teacher import compare

RUNS = ROOT / "runs"


class Masks(Session):
    def __init__(self, args):
        super().__init__(args)
        self.arms = (
            "stock",
            "repeat",
            "independent",
            "head",
            "gdn",
            "qsa",
            "pairs",
            "hc",
            "worker",
            "recheck",
        )

    def enable(self, arm):
        names = {
            "stock": set(),
            "repeat": set(),
            "head": {"vllm"},
            "independent": {"vllm"},
            "gdn": {"vllm", "gdn_pair"},
            "qsa": {"vllm", "qsa_pair"},
            "pairs": {"vllm", "gdn_pair", "qsa_pair"},
            "hc": {"vllm", "hc_up_mix"},
            "worker": set(self.dispatch),
            "recheck": set(self.dispatch),
        }[arm]
        for name, (fn, graph, eager) in self.dispatch.items():
            fn.graph = graph if name in names else {}
            fn.eager = eager if name in names else {}
            if arm == "head" and name == "vllm":
                fn.graph = {}
                fn.eager = {k: v for k, v in eager.items() if k[1] == 248320}

    def diagnose(self):
        case = f"ids_1_{self.args.prompt}"

        def history(name):
            return load_file(str(RUNS / name / (case + ".safetensors")))["logits"][
                :, : self.args.steps
            ]

        stock = history("teacher_ref")
        frozen = history(self.args.compare) if self.args.compare else None
        forced = json.loads(
            (RUNS / "model_stock" / f"b1_n{self.args.prompt}.json").read_text()
        )
        assert len(forced) == 1 and len(forced[0]) >= self.args.steps >= 8
        forced = [forced[0][: self.args.steps]]
        seqs = [[(101 + 7 * t) % 18000 + 32 for t in range(self.args.prompt)]]
        results = {}
        rows = []
        for name in self.arms:
            _, _, out = self.request(name, 1, forced, diagnostic=True)
            out = out.transpose(0, 1).contiguous()
            assert out.shape == stock.shape
            if results:
                assert torch.equal(out[:, 0], results["stock"][:, 0])
            cross = int((frozen != out).sum()) if frozen is not None else None
            positions = list(compare(case, stock, out, seqs, forced))
            for pos in positions:
                step = pos["step"]
                diff = {
                    f"vs_{baseline}": int((prior[:, step] != out[:, step]).sum())
                    if prior is not None
                    else None
                    for baseline, prior in [
                        ("common", results.get("stock", out)),
                        ("independent", results.get("independent")),
                        ("archived", frozen),
                    ]
                }
                rows.append(dict(arm=name, **pos, **diff))
            selected = positions[7]
            print(
                name,
                "vs archived",
                cross,
                "mismatches",
                sum(not r["match"] for r in positions),
                "top1[7]",
                selected["test_top"],
                "regret",
                round(selected["top_regret"], 4),
                "nll",
                round(selected["test_nll"], 4),
                flush=True,
            )
            results[name] = out
        for base, repeat in (("stock", "repeat"), ("worker", "recheck")):
            mismatches = (results[base] != results[repeat]).sum((0, 2))
            print("DUPLICATE", base, mismatches.tolist(), flush=True)
        with (RUNS / (self.args.tag + ".csv")).open("x", newline="") as h:
            w = csv.DictWriter(h, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        assert torch.equal(results["stock"], results["repeat"])
        assert torch.equal(results["worker"], results["recheck"])
        if self.args.exact:
            assert torch.equal(results["worker"], frozen), (
                "The new run did not reproduce the archived endpoint."
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("--compare")
    p.add_argument("--exact", action="store_true")
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--prompt", type=int, default=16)
    p.add_argument("--steps", type=int, default=18)
    p.set_defaults(batches=[1], warm=3, profile=False)
    args = p.parse_args()
    session = Masks(args)
    with torch.inference_mode(), session.install():
        session.prepare()
        session.diagnose()
