"""Validate and time lesson 12 configurations on one exclusive RDNA 4 GPU."""

import math
import random
import statistics
from dataclasses import asdict, dataclass

import torch
from flydsl.compiler.diagnostics import DSLCompileError
from flydsl.compiler.external_llvm import ExternalLLVMError

MIB = 1024**2
GUARD = 32
OUTPUT_GUARD = -431


def _decode_rows(packed, scales):
    levels = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6],
        device=packed.device,
    )
    result = torch.empty((packed.shape[0], packed.shape[1] * 2), device=packed.device)
    result[:, 0::2] = levels[(packed & 15).long()]
    result[:, 1::2] = levels[(packed >> 4).long()]
    factors = (scales.float() - 127).exp2().masked_fill(scales == 255, torch.nan)
    result.view(len(result), -1, 32).mul_(factors.unsqueeze(-1))
    return result


def _error_stats(actual, expected):
    delta = (actual.float() - expected).abs()
    channel_rms = expected.square().mean(dim=0).sqrt()
    floor = expected.square().mean().sqrt().clamp_min(1e-30) * 1e-5
    # BF16 rounding contributes up to 1/256 of an output's magnitude. Allow a
    # small per-channel absolute error for near-zero values after FP32 sums.
    tolerance = expected.abs() * 0.005 + channel_rms * 0.001 + floor
    return torch.stack(
        (
            delta.square().sum(dtype=torch.float64),
            expected.square().sum(dtype=torch.float64),
            (delta / tolerance).amax(),
        )
    )


def _checked(stats):
    numerator, denominator, max_ratio = stats.tolist()
    relative_rms = math.sqrt(numerator / max(denominator, 1e-60))
    if not (relative_rms <= 0.005 and max_ratio <= 1):
        raise AssertionError(
            f"checkpoint relative RMS {relative_rms:.5g}; "
            f"maximum error/tolerance {max_ratio:.5g}"
        )
    return {"relative_rms": relative_rms, "max_error_to_tolerance": max_ratio}


@dataclass
class _Trial:
    graph: torch.cuda.CUDAGraph
    events: tuple
    workspace: tuple | None
    row: dict


class MeasurementEngine:
    def __init__(self, lesson, *, graph_budget_mib=1024, evict_mib=256, batch_size=16):
        if min(graph_budget_mib, evict_mib, batch_size) <= 0:
            raise ValueError(
                "graph budget, eviction buffer and batch size must be positive"
            )
        self.lesson = lesson
        self.graph_budget = graph_budget_mib * MIB
        self.evict_mib = evict_mib
        self.batch_size = batch_size
        self.flush = None

    def problem(self, shape, packed, scales, *, seed):
        if self.flush is None or self.flush.device != packed.device:
            self.flush = torch.ones(
                self.evict_mib * MIB, dtype=torch.uint8, device=packed.device
            )
        return _Problem(self, tuple(shape), packed, scales, seed)


class _Problem:
    def __init__(self, engine, shape, packed, scales, seed):
        self.engine = engine
        self.lesson = engine.lesson
        self.shape = shape
        self.packed, self.scales = packed, scales
        self.seed = seed
        self.device = packed.device
        self.stream = torch.cuda.Stream(device=self.device)
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        self.hot_calls = 8 if shape[0] < 128 else 2 if shape[0] < 2048 else 1
        m, n, k = shape
        if packed.shape != (n, k // 2) or scales.shape != (n, k // 32):
            raise ValueError(f"checkpoint tensor dimensions do not match {shape}")
        self.weights = self.lesson["prepare_lane_weights"](packed, scales)
        self.folded = self.weights.folded
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.stream):
            generator = torch.Generator(device=self.device).manual_seed(seed)
            self.a = torch.randn((m, k), generator=generator, device=self.device).to(
                torch.float8_e4m3fn
            )
            self.storage = torch.empty(
                (m * n + 2 * GUARD,), dtype=torch.bfloat16, device=self.device
            )
            self.out = self.storage[GUARD:-GUARD].view(m, n)
            self.rows = self._sample_indices(m, 96, 32, generator)
            self.cols = self._sample_indices(n, 96, 32, generator)
            self.base_rows = self.a.view(torch.uint8)[self.rows]
            self.changed_rows = (
                torch.randn(
                    self.base_rows.shape, generator=generator, device=self.device
                )
                .to(torch.float8_e4m3fn)
                .view(torch.uint8)
            )
            dense = _decode_rows(packed[self.cols], scales[self.cols])
            self.expected = self.base_rows.view(torch.float8_e4m3fn).float() @ dense.T
            self.expected_changed = (
                self.changed_rows.view(torch.float8_e4m3fn).float() @ dense.T
            )
        self.conditioning = None

    def _sample_indices(self, extent, evenly_spaced, random_count, generator):
        if extent <= evenly_spaced + random_count:
            return torch.arange(extent, device=self.device)
        return torch.cat(
            (
                torch.linspace(0, extent - 1, evenly_spaced, device=self.device).long(),
                torch.randperm(extent, generator=generator, device=self.device)[
                    :random_count
                ],
            )
        ).unique()

    def _launch(self, config):
        self.lesson["matmul_mxfp4_lanes"](
            self.a, self.weights, out=self.out, config=config
        )

    def _workspace(self, config):
        return self.lesson["_workspace_for"](
            config,
            self.shape,
            self.device,
            self.stream,
            self.lesson["_capture_id"](self.stream),
        )

    def _scratch_bytes(self, config):
        if config.split_k == 1:
            return 0
        m, n, _ = self.shape
        bm, bn = config.group_tile_m, config.group_tile_n
        tiles = (
            math.ceil(m / (bm * config.wave_groups_m))
            * math.ceil(n / (bn * config.wave_groups_n))
            * config.wave_groups
        )
        return 4 * (tiles * (bm * bn * config.split_k + config.compute_threads) + 32)

    def _poison_output(self, full=False):
        self.storage[:GUARD].fill_(OUTPUT_GUARD)
        self.storage[-GUARD:].fill_(OUTPUT_GUARD)
        if full:
            self.out.fill_(float("nan"))
        else:
            self.out[self.rows[:, None], self.cols] = float("nan")

    def _check_guards(self, workspace):
        guards = [
            (self.storage[:GUARD] == OUTPUT_GUARD).all(),
            (self.storage[-GUARD:] == OUTPUT_GUARD).all(),
        ]
        if workspace is not None:
            partials, counters = workspace
            guards.extend(
                ((partials[-16:] == -777).all(), (counters[-16:] == -123).all())
            )
            guards.append((counters[:-16] == 0).all())
        if not bool(torch.stack(guards).all()):
            raise AssertionError(
                "output or workspace guard changed, or split counters are live"
            )

    def _check_sample(self, expected, workspace):
        actual = self.out[self.rows[:, None], self.cols]
        result = _checked(_error_stats(actual, expected))
        self._check_guards(workspace)
        return result

    def _capture(self, config):
        graph = torch.cuda.CUDAGraph()
        events = tuple(
            torch.cuda.Event(enable_timing=True, external=True) for _ in range(3)
        )
        with torch.cuda.graph(graph, stream=self.stream):
            events[0].record()
            self._launch(config)
            events[1].record()
            for _ in range(self.hot_calls):
                self._launch(config)
            events[2].record()
            workspace = self._workspace(config)
        return graph, events, workspace

    def _prepare_trial(self, config, row):
        self._poison_output()
        self._launch(config)
        scratch = self._workspace(config)
        eager = self._check_sample(self.expected, scratch)
        self.lesson["_workspace_for"].cache_clear()
        del scratch

        graph, events, workspace = self._capture(config)
        try:
            self._poison_output()
            graph.replay()
            original = self._check_sample(self.expected, workspace)
            self.a.view(torch.uint8).index_copy_(0, self.rows, self.changed_rows)
            try:
                self._poison_output()
                graph.replay()
                changed = self._check_sample(self.expected_changed, workspace)
            finally:
                self.a.view(torch.uint8).index_copy_(0, self.rows, self.base_rows)
            row["checks"] = {
                "eager": eager,
                "graph": original,
                "changed_graph": changed,
            }
            return _Trial(graph, events, workspace, row)
        except BaseException:
            self.stream.synchronize()
            graph.reset()
            raise
        finally:
            self.lesson["_workspace_for"].cache_clear()

    def _condition(self):
        if self.conditioning is None:
            self.conditioning = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.conditioning, stream=self.stream):
                self.engine.flush.sum(dtype=torch.int32)
                self.a.view(torch.uint8).sum(dtype=torch.int32)
        self.conditioning.replay()

    def _time_batch(self, trials, rounds, rng):
        order = list(trials)
        for _ in range(rounds):
            rng.shuffle(order)
            for label in order:
                self._condition()
                trials[label].graph.replay()
            self.stream.synchronize()
            for label in order:
                trial = trials[label]
                first, middle, last = trial.events
                evicted = first.elapsed_time(middle) * 1000
                hot = middle.elapsed_time(last) * 1000 / self.hot_calls
                if not all(math.isfinite(v) and v > 0 for v in (hot, evicted)):
                    raise RuntimeError(
                        f"invalid HIP event times for {label}: {hot}, {evicted}"
                    )
                trial.row["hot_us"].append(hot)
                trial.row["evicted_us"].append(evicted)

    @torch.inference_mode()
    def measure(self, candidates, *, rounds=3, checkpoint=None, started=None):
        """Measure bounded randomized batches and report each completed row."""
        if rounds < 1:
            raise ValueError("rounds must be positive")
        result = {}
        trials = {}
        rng = random.Random(self.seed)

        def finish(label, row, status="ok", detail=None):
            row["status"] = status
            if detail is not None:
                row["detail"] = str(detail)
            else:
                row["score_us"] = math.sqrt(
                    statistics.median(row["hot_us"])
                    * statistics.median(row["evicted_us"])
                )
            result[label] = row
            if checkpoint is not None:
                checkpoint(label, row)

        def flush_trials():
            if trials:
                self._time_batch(trials, rounds, rng)
                for label, trial in trials.items():
                    finish(label, trial.row)
                    trial.graph.reset()
                trials.clear()

        order = list(candidates)
        rng.shuffle(order)
        scratch_total = 0
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            try:
                for label in order:
                    config = candidates[label]
                    row = {"hot_us": [], "evicted_us": []}
                    try:
                        if isinstance(config, dict):
                            config = self.lesson["Config"](**config)
                        row["config"] = asdict(config)
                        self.lesson["validate_config"](config, self.shape)
                    except (TypeError, ValueError) as error:
                        finish(label, row, "invalid", error)
                        continue

                    scratch = self._scratch_bytes(config)
                    row["scratch_bytes"] = scratch
                    if (
                        len(trials) >= self.engine.batch_size
                        or scratch_total + scratch > self.engine.graph_budget
                    ):
                        flush_trials()
                        scratch_total = 0
                    if started is not None:
                        started(label)
                    try:
                        free, _ = torch.cuda.mem_get_info(self.device)
                        reserved = torch.cuda.memory_reserved(self.device)
                        allocated = torch.cuda.memory_allocated(self.device)
                        if scratch + 256 * MIB > free + reserved - allocated:
                            raise torch.OutOfMemoryError(
                                "insufficient VRAM for split workspace"
                            )
                        trials[label] = self._prepare_trial(config, row)
                        scratch_total += scratch
                    except (DSLCompileError, ExternalLLVMError) as error:
                        finish(label, row, "compile_error", error)
                    except torch.OutOfMemoryError as error:
                        finish(label, row, "out_of_memory", error)
                        torch.cuda.empty_cache()
                    except AssertionError as error:
                        finish(label, row, "incorrect", error)
                    finally:
                        self.lesson["_workspace_for"].cache_clear()
                flush_trials()
            finally:
                self.stream.synchronize()
                for trial in trials.values():
                    trial.graph.reset()
                self.lesson["_workspace_for"].cache_clear()
        return result

    @torch.inference_mode()
    def verify(self, config):
        """Verify every output on the current problem against decoded FP32 GEMM."""
        if isinstance(config, dict):
            config = self.lesson["Config"](**config)
        self.lesson["validate_config"](config, self.shape)
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            try:
                self._poison_output(full=True)
                self._launch(config)
                self._check_guards(self._workspace(config))
                a = self.a.float()
                totals = torch.zeros(3, dtype=torch.float64, device=self.device)
                for start in range(0, self.shape[1], 512):
                    cols = slice(start, start + 512)
                    dense = _decode_rows(self.packed[cols], self.scales[cols])
                    stats = _error_stats(self.out[:, cols], a @ dense.T)
                    totals[:2].add_(stats[:2])
                    totals[2] = torch.maximum(totals[2], stats[2])
                result = _checked(totals)
                result.update(
                    seed=self.seed,
                    checked_values=self.shape[0] * self.shape[1],
                )
                return result
            finally:
                self.stream.synchronize()
                self.lesson["_workspace_for"].cache_clear()
