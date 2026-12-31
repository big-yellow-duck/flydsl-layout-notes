"""CPU-only regressions for gfx1151 measurements. Run from this directory."""

import unittest, json
from types import SimpleNamespace as NS
from unittest.mock import patch
from request_ids import public_ids
import refine_heads
import quadrant_search
import hc_tiles


class OutputOrder(unittest.TestCase):
    def test_match_external_without_sorting_or_trimming(self):
        states = {
            internal: NS(external_req_id=external)
            for internal, external in [("9-x", "9"), ("10-a", "10"), ("a-b-c", "a-b")]
        }
        engine = NS(output_processor=NS(request_states=states))
        self.assertEqual(
            public_ids(engine, ["10-a", "9-x", "a-b-c"]), ["10", "9", "a-b"]
        )
        self.assertEqual(public_ids(engine, ["9", "10"]), ["9", "10"])
        with self.assertRaises(AssertionError):
            public_ids(engine, ["10-a", "10"])
        with self.assertRaises(ValueError):
            public_ids(engine, ["no-such-id"])


class Geometry(unittest.TestCase):
    def test_valid(self):
        for arch in ("gfx1100", "gfx1151", "gfx1201"):
            for m, n, k in [
                (128, 248320, 2048),
                (256, 100512, 2304),
                (512, 201024, 4608),
                (512, 248320, 5120),
                (2048, 12288, 2048),
            ]:
                pool = quadrant_search.space(m, n, k, k, arch=arch)
                self.assertEqual(len(pool), 150)
                self.assertEqual(
                    len(pool), len(set(json.dumps(r, sort_keys=True) for r in pool))
                )
                for c in pool:
                    bm, bn, bk, wm, wn, st = [
                        c[q]
                        for q in (
                            "group_tile_m",
                            "group_tile_n",
                            "stage_k",
                            "waves_m",
                            "waves_n",
                            "stages",
                        )
                    ]
                    lanes = wm * wn * 256 // bk
                    self.assertEqual(
                        (
                            m % bm,
                            bm % (32 * wm),
                            bn % (32 * wn),
                            bm % lanes,
                            bn % lanes,
                            k % (bk * st),
                        ),
                        (0,) * 6,
                    )
                    self.assertLessEqual((bm + bn) * bk * st, 32768)

    def test_hc(self):
        a = list(hc_tiles.geometry(512))
        self.assertEqual({48, 96, 144}, {t[1] for t in a})
        self.assertTrue(all(((272 + t[1] - 1) // t[1]) * t[1] == 288 for t in a))


class Refresh(unittest.TestCase):
    def test_two_independent_controls_and_two_outputs(self):
        key = "gfx1151/16/248320/2048/2048"
        old = {"kernel": "packed"}
        new = {"kernel": "prefetch"}
        current = {key: dict(status="selected", spec=json.dumps(old))}
        items = [
            dict(
                key=key,
                mode="graph",
                m=16,
                status="selected",
                spec=json.dumps(new),
                saved_pct=7.0,
            ),
            dict(key=key, mode="eager", m=16, **current[key], saved_pct=4.2),
        ]
        metadata = {
            "hlive_heads": {key: new},
            "hlive_prior": {key: old},
            "hlive_next": {key: new},
        }
        stats = dict(min_saved_pct=3.5, drift_pct=0.7, wins=[22, 21])
        trials = {}

        def rows(tags):
            for name in tags:
                yield trials[name]

        for cast in (True, False):
            for j in "ab":
                tag = ("cast" if cast else "raw") + "_" + j
                trials["hcmp_" + tag] = dict(
                    key=key,
                    seed=len(trials) + 1,
                    spec=new,
                    incumbent=old,
                    rounds=24,
                    eviction="read",
                    candidate=True,
                    cast_fp32=cast,
                    changed_argmax_rows=0,
                    summary=dict(evicted=stats.copy(), repeated=stats.copy()),
                )
        with (
            patch.object(refine_heads, "incumbents", return_value=items),
            patch.object(
                refine_heads, "candidates", return_value={key: json.dumps(new)}
            ),
            patch.object(refine_heads, "data", side_effect=metadata.__getitem__),
            patch.object(refine_heads, "rows", side_effect=rows),
        ):
            self.assertIn(key, refine_heads.approved(current))
            trials["hcmp_raw_b"]["summary"]["evicted"]["drift_pct"] = 2.0
            self.assertNotIn(key, refine_heads.approved(current))
            trials["hcmp_raw_b"]["summary"]["evicted"]["drift_pct"] = 0.7
            trials["hcmp_cast_a"]["changed_argmax_rows"] = 1
            self.assertNotIn(key, refine_heads.approved(current))
            trials["hcmp_raw_b"]["seed"] = trials["hcmp_raw_a"]["seed"]
            with self.assertRaises(AssertionError):
                refine_heads.approved(current)


class HeadWidths(unittest.TestCase):
    def test_exact_batch_widths_fill_eager_gaps_once(self):
        import decode_widths as widths

        targets = list(widths.targets())
        self.assertEqual(len(targets), 396)
        self.assertEqual(len({k for k, *_ in targets}), 396)
        for sid in widths.IDS:
            for pad in (0, 64):
                current = widths.BASE | (widths.EXTRA if sid <= 5 else set())
                new = {m for k, i, m, d in targets if sid == i and pad == d}
                self.assertFalse(current & new)
                self.assertEqual(current | new, set(range(1, 65)))

    def test_do_not_transfer_invalid_dot(self):
        import decode_widths as widths

        dot = dict(kernel="packed")
        tile = dict(kernel="pipeline", group_tile_m=32)
        choices = [(0.6, 16, dot), (0.8, 32, tile)]
        self.assertEqual(widths.top(choices, 14, 1), [dot])
        self.assertEqual(widths.top(choices, 17, 1), [tile])


class GraphComparison(unittest.TestCase):
    def test_same_histories_both_controls_all_orderings(self):
        import graph_dual_report as dual
        import itertools
        from tempfile import TemporaryDirectory
        from pathlib import Path

        with TemporaryDirectory() as scratch:
            paths = []
            for seed in (1, 2):
                records = []
                for name in dual.ARMS:
                    records.append(
                        dict(
                            check=dict(
                                arm=name,
                                batch=1,
                                steps=8,
                                logits=8 * 248320,
                                changed=0,
                                choices=0,
                                max_rel_l2=0,
                                history="a",
                            )
                        )
                    )
                for number, order in enumerate(itertools.permutations(dual.ARMS)):
                    for slot, arm in enumerate(order):
                        t = {
                            "stock": 10.0,
                            "repeat": 10.0,
                            "independent": 9.5,
                            "worker": 9.0,
                        }[arm]
                        records.append(
                            dict(
                                arm=arm,
                                batch=1,
                                history="a",
                                steps=8,
                                warm=3,
                                graph_ms=[t] * 5,
                                clock="hip_event_per_replay",
                                seed=seed,
                                reverse=seed == 2,
                                round=number,
                                slot=slot,
                            )
                        )
                path = Path(scratch) / (str(seed) + ".jsonl")

                def save(lines):
                    path.write_text("".join(json.dumps(r) + "\n" for r in lines))

                save(records)
                paths.append(path)
            timings = dual.summarize(paths)
            self.assertEqual([r["metric"] for r in timings], ["graph_ms"])
            self.assertTrue(all(r["worker_vs_stock_passes"] for r in timings))
            self.assertAlmostEqual(timings[0]["worker_vs_stock_pct"], 10)
            for wrong in (
                records[:-4],
                [*records[:-1], dict(records[-1], clock="host")],
                [*records[:-1], dict(records[-1], graph_ms=[0] * 5)],
                [*records[:-1], dict(records[-1], graph_ms=[9.0] * 4)],
                [*records[:-1], dict(records[-1], slot=1)],
                [*records[:-1], dict(records[-1], history="b")],
            ):
                save(wrong)
                with self.assertRaises(AssertionError):
                    dual.summarize(paths)

    def test_reject_drift_that_exceeds_gain(self):
        import graph_dual_report as dual
        import itertools

        values = dict(stock=10, repeat=9, independent=9.5, worker=8.8)
        rows = {
            i: {arm: dict(slot=j, graph_ms=values[arm]) for j, arm in enumerate(order)}
            for i, order in enumerate(itertools.permutations(dual.ARMS))
        }
        result = dual.stats(rows, "graph_ms")
        self.assertEqual(result["worker_vs_stock_wins"], 24)
        self.assertLess(result["worker_vs_stock_pct"], 2 * result["drift_pct"])


class DecodeTrace(unittest.TestCase):
    def test_pair_and_mixer_totals(self):
        import dynamic_audit as audit

        plan = {
            "gdn_pair": dict(captured=[[48, 12288, 64, 2048, 2112, 2112]]),
            "qsa_pair": dict(captured=[[56, 9216, 640, 2048, 2112, 2112]]),
            "hc_up_mix": dict(captured=[[48, 8192, 256, 272], [48, 8192, 256, 256]]),
        }
        base = dict(
            tag="dual_worker_48",
            steps=5,
            graph_calls=1,
            graph_ids=[9],
            in_graph=400,
            graph_families={"gdn_pair": 150, "hc_gated_wmma": 400, "hc_split_wmma": 5},
            outside_families={"packed": 5},
        )
        self.assertEqual(
            audit.inspect(base, 48, plan, True),
            dict(
                hc_graph=81,
                hc_eager=0,
                gdn_graph=30,
                qsa_graph=0,
                shared_swiglu=0,
                shared_down=0,
            ),
        )
        for row in (
            dict(base, graph_ids=[1, 2]),
            dict(base, graph_calls=0),
            dict(base, graph_families={"gdn_pair": 150, "hc_gated_wmma": 400}),
            dict(base, graph_families={"gdn_pair": 200, "hc_gated_wmma": 405}),
            dict(base, outside_families={"gdn_pair": 5}),
        ):
            with self.assertRaises(AssertionError):
                audit.inspect(row, 48, plan, True)
        with self.assertRaises(AssertionError):
            audit.inspect(base, 48, plan, False)

    def test_shared(self):
        from model_report import shared_counts

        key = [4, 1024, 2048, 2112]
        plan = dict(shared_mlp=dict(stages=[(key, True, False)], captured=[key]))
        base = dict(
            tag="decode",
            steps=5,
            graph_calls=1,
            graph_families=dict(shared_swiglu=200),
            outside_families={},
        )
        self.assertEqual(
            shared_counts(base, plan, 4), dict(shared_swiglu=40, shared_down=0)
        )
        for row in (
            dict(base, graph_calls=0),
            dict(base, graph_families=dict(shared_swiglu=199)),
            dict(base, graph_families=dict(shared_swiglu=200, shared_down=200)),
            dict(base, outside_families=dict(shared_down=5)),
        ):
            with self.assertRaises(AssertionError):
                shared_counts(row, plan, 4)
        with self.assertRaises(AssertionError):
            shared_counts(base, plan, 5)

    def test_body_and_eager_head_widths(self):
        import dynamic_audit as audit
        from pathlib import Path
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root / "run"
            p.mkdir()
            steps = []
            regions = []
            for i, m in enumerate((4, 3, 2, 1)):
                name = f"shrink_{i:03d}"
                n = 128 if not i else (4 if m == 3 else m)
                desc = dict(
                    req=m,
                    scheduled=m * 32 if not i else m,
                    mode="PIECEWISE" if not i else "FULL",
                    rows=n,
                    padded=n,
                )
                head = dict(
                    m=m, selected=m == 3, capturing=False, bias=None, pitch=2112
                )
                steps.append(
                    dict(
                        step=i,
                        tag=name,
                        decisions=[desc],
                        samples=[[m, m, 248320]],
                        head=[head],
                    )
                )
                regions.append(
                    dict(
                        tag=name,
                        steps=1,
                        graph_calls=42 if not i else 1,
                        graph_ids=[n],
                        in_graph=400,
                        graph_families={},
                        outside_families={"packed": 1} if m == 3 else {},
                        new_outside=int(m == 3),
                        new_in_graph=0,
                        all_kernels=600,
                    )
                )
            data = dict(
                limit=4,
                selector=True,
                tokens=[[1] * q for q in range(1, 5)],
                steps=steps,
            )
            (p / "observed.json").write_text(json.dumps(data))
            state = dict(vllm=dict(missed=[], captured=[[4, 12288, 2048, 2112]]))
            for phase in ("loaded", "done"):
                (p / f"dispatch_{phase}.json").write_text(json.dumps(state))
            with (
                patch.object(audit, "runs", root),
                patch.object(audit, "trace", return_value=regions),
            ):
                rows, _ = audit.shrinking("run", selector=True)
                self.assertEqual((rows[1]["rows"], rows[1]["head_m"]), (4, 3))
                regions[1]["new_outside"] = 0
                with self.assertRaises(AssertionError):
                    audit.shrinking("run", selector=True)
                regions[1]["new_outside"] = 1
                state["vllm"]["missed"] = [[4, 12288, 2048, 2112]]
                (p / "dispatch_done.json").write_text(json.dumps(state))
                with self.assertRaises(AssertionError):
                    audit.shrinking("run", selector=True)


if __name__ == "__main__":
    unittest.main()
