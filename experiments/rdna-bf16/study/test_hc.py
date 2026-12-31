"""The HC policy accepts only per-mode evidence against unchanged selectors."""

import itertools, unittest, copy, json, tempfile
from pathlib import Path
from hc_gated import review, counters
from hc_gated.plans import route_key
import preflight

KEY = route_key("gfx1100", 32, 272)
CONFIG = {"kernel": "wmma", "silu": True}


def record(rotation=False, trial=55.0, key=KEY):
    modes = ("rotate",) if rotation else ("read", "warm")
    return dict(
        key=key,
        actual=False,
        weights=False,
        chunk=0,
        rounds=24,
        aa=True,
        rotate=rotation,
        seed=9,
        reverse=False,
        layers=80 if rotation else 1,
        orders=list(itertools.permutations(range(4))),
        specs=[dict(CONFIG)],
        independent={"kernel": "prefetch"},
        errors=[[0.001, 0.001]] * 4,
        times={
            mode: [[100.0] * 24, [100.0] * 24, [75.0] * 24, [trial] * 24]
            for mode in modes
        },
    )


def runs(**kwargs):
    a = record(**kwargs)
    b = copy.deepcopy(a)
    b.update(seed=10, reverse=True)
    return [a, b]


class TestGating(unittest.TestCase):
    def test_modes_and_controls(self):
        self.assertTrue(review.passed(runs()))
        for seat in (0, 1, 2):
            data = runs()
            data[1]["times"]["warm"][seat] = [54.9] * 24
            self.assertFalse(review.passed(data))
        data = runs()
        data[1]["times"]["read"][1] = [125.0] * 24
        self.assertFalse(review.passed(data))

    def test_order_and_win_fraction(self):
        a = runs()
        a[1]["times"]["read"][-1] = [100.0] * 7 + [55.0] * 17
        self.assertFalse(review.passed(a))
        a = runs()
        a[0]["orders"][-1] = a[0]["orders"][0]
        with self.assertRaises(AssertionError):
            review.passed(a)

    def test_rotation_is_required(self):
        sel = {KEY.replace("/272", "/256"): {"kernel": "prefetch"}}
        data = {KEY: runs()}
        with self.assertRaises(AssertionError):
            review.policy(data, {}, sel)
        rot = {KEY: runs(rotation=True)}
        rows, accepted = review.policy(data, rot, sel)
        self.assertEqual(accepted, {KEY: CONFIG})
        self.assertEqual(rows[0]["layers"], 80)
        rot[KEY][1]["times"]["rotate"][3] = [76] * 24
        self.assertFalse(review.policy(data, rot, sel)[1])
        with self.assertRaises(ValueError):
            review.policy(data, rot, {})
        rot[KEY][1]["independent"] = None
        with self.assertRaises(AssertionError):
            review.policy(data, rot, sel)

    def test_final_only_and_native(self):
        k = route_key("gfx1151", 2, 256)
        r = runs(key=k)
        for entry in r:
            entry["independent"] = None
        rows, approved = review.policy(
            {k: r}, {}, {"gfx1151/2/8192/256/256": {"kernel": "prefetch"}}
        )
        self.assertEqual(approved, {k: CONFIG})
        self.assertEqual(rows[0]["baseline"], "p0_fused")
        self.assertEqual(rows[0]["layers"], 0)

    def test_long_eager_only(self):
        k = route_key("gfx1201", 8192, 256)
        entries = {k: runs(key=k)}
        prior = {k: {"kernel": "prefetch"}}
        self.assertEqual(review.policy(entries, {}, prior, True)[1], {k: CONFIG})
        with self.assertRaises(AssertionError):
            review.policy(entries, {}, prior, False)

    def test_bad_reuse_blocked(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "a"
            p.write_text(json.dumps(record()))
            with self.assertRaises(AssertionError):
                review.dual([p, p])
            data = record()
            data["errors"][-1][0] = float("nan")
            p.write_text(json.dumps(data))
            with self.assertRaises(AssertionError):
                list(review.samples([p]))

    def test_complete_dispatch_accounting(self):
        import csv
        from lab1151.summarize_pmc import profile_samples

        with tempfile.TemporaryDirectory() as t:
            root = Path(t)

            def save(kind, rows):
                with (root / ("gemm_" + kind + ".csv")).open("w") as f:
                    w = csv.DictWriter(f, fieldnames=rows[0])
                    w.writeheader()
                    w.writerows(rows)

            marker = dict(
                Domain="MARKER_CORE_RANGE_API",
                Correlation_Id="3",
                Function="hgraph_4_272_worker_1",
            )
            common = dict(
                Correlation_Id="3",
                Kernel_Name="_hc_up_mix_dot_0",
                Dispatch_Id="13",
                Scratch_Size=0,
                VGPR_Count=48,
                LDS_Block_Size=32,
            )
            geometry = dict(
                common,
                Grid_Size_X=128,
                Grid_Size_Y=1,
                Grid_Size_Z=1,
                Workgroup_Size_X=64,
                Workgroup_Size_Y=1,
                Workgroup_Size_Z=1,
            )
            counter = dict(
                common,
                Grid_Size=128,
                Workgroup_Size=64,
                Counter_Name="SQ_WAVES",
                Counter_Value=4,
            )
            save("marker_api_trace", [marker])
            save("kernel_trace", [geometry])

            def sample():
                return profile_samples(root, counters.decode, complete=True)

            for spelling in ("SQ_WAVES", "SQ_WAVES_sum"):
                save("counter_collection", [dict(counter, Counter_Name=spelling)])
                groups, bad, _ = sample()
                self.assertFalse(bad)
                self.assertEqual(next(iter(groups.values()))["SQ_WAVES_sum"], 4)
            for broken in (
                dict(counter, Counter_Value=3),
                dict(counter, Scratch_Size=8),
                dict(counter, Kernel_Name="wrong"),
            ):
                save("counter_collection", [broken])
                self.assertTrue(sample()[1])
                self.assertFalse(sample()[2])
            save("counter_collection", [counter])
            save("kernel_trace", [geometry, dict(geometry, Dispatch_Id="14")])
            with self.assertRaises(ValueError):
                sample()

    def test_hc_stubs(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "hc_routes.json"
            p.write_text(
                json.dumps(
                    {
                        route_key(a, m, p): dict(
                            kernel="dot" if m < 9 else ("split" if m == 16 else "wmma"),
                            silu=p == 272,
                        )
                        for a in ("gfx1151", "gfx1100", "gfx1201")
                        for m in (1, 16, 32)
                        for p in (256, 272)
                    }
                )
            )
            results = preflight.run([p])
            self.assertEqual((results["hc"], results["failed"]), (18, 0))


if __name__ == "__main__":
    unittest.main()
