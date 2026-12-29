# Tune and verify the RDNA 4 NVFP4 layer

[Results](README.md) · [Full-layer timings](timings.md) · [Promotion rules](PROTOCOL.md) · [Measured progression](progression.csv) · [Screen inventory](search.csv)

## What has to win?

Use the [standalone lessons](../../lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna4/w8a8/README.md). The integration exercise chooses a whole graph from the branches. The branch comparison starts at their last shared implementation, lesson 04. A direct call at M = 32 can still beat a grouped call. The selector is free to cross that boundary if it wins another paired test. Identical dispatches must produce identical results.

| Comparison | Coverage | How the predecessor was tuned |
| --- | --- | --- |
| 01 → 02 | 3 token counts × 3 activations | Fix 16 rows, try 1, 2, 4 and 8 K16 groups per loop |
| 02 → 03 | Same 9 calls | 16 or 32 rows, each of the four K depths |
| 03 → 04 | All 70 model and M pairs | 16, 32, 48 or 64 rows and four K depths |
| 04 → 05 | 25 cases, M = 1 through 16 | Same 16 pairs, plus the original default as a separate control |
| 04 → 06 | 15 cases, M = 32 through 128 | Same controls |
| 04 → 07 | 30 cases, M = 256 through 8,192 | Same controls |
| 04 → 08 | All 70 pairs | Same controls and the standalone specialist for changed dispatches |

The first two comparisons use H = 512, I = 256, 16 experts and two slots at M = 1, 32 and 257. [early.py](early.py) finishes the partial lessons through a reduced BF16 result. They run eagerly with synchronization around the same inputs and outputs on both sides. Later comparisons use HIP graphs. Never compare an eager time to a graph time.

[controls.py](controls.py) specializes temporary copies of earlier lessons. It verifies each choice, ranks eight warmed measurements per choice, then measures again against the winner. [qualify.py](qualify.py) loads the actual standalone files. It compares four graphs on identical resident inputs, alternating replay order and reversing after each rotation. It checks fresh, changed and restored inputs before timing. All paired results require a lower candidate median, a positive median of the per-round savings and a strict majority of wins.

## Verify the saved evidence without a GPU

Run from the notes repository root. The optional checkout argument below points to a trusted vLLM tree at `db44ef65`. The [comparison](check_integration.py) checks all 70 presets and 40,960 dispatches. The report checks lesson hashes, routing histograms, replay results, pinned choices, captured graph counts and paired decisions.

```bash
p=experiments/nvfp4-moe-rdna4
out=$(mktemp -d)
pixi run --frozen python "$p/check_integration.py" /path/to/vllm
pixi run --frozen python "$p/report.py" --snapshot --out "$out"
pixi run --frozen python "$p/inspector.py" --out "$out"
pixi run --frozen python "$p/inventory.py" --write "$out/search.csv"
pixi run --frozen python "$p/prefill/ledger.py" --write "$out/studies.csv"
pixi run --frozen python "$p/records.py" "$out/archive"
```

`--snapshot` reports every measured PR dispatch, including failures against specialists. It still requires the tuned and default lesson 04 comparisons to pass. It keeps lesson 08 outside [the progression](progression.csv). Without this option the report requires every comparison to pass. The historical search contains rejected and interrupted trials. [The index](results/archive.csv) records each file's size and SHA-256 digest. The prefill search has its [own archive](prefill/results/archive.csv).

## Repeat the measurements

Use GPU 1 for the timing loop. The supplied control and calibration identify the original device, course lock and ROCm stack. On another card regenerate controls and calibration before comparing. The isolation checks used GPU 0 of the same model.

```bash
export FLYDSL_GPU_ARCH=gfx1201 OMP_NUM_THREADS=4
ROCR_VISIBLE_DEVICES=0 pixi run --frozen python "$p/standalone.py" "$out/standalone.jsonl"
export ROCR_VISIBLE_DEVICES=1
pixi run --frozen python "$p/qualify.py" "$out/qualified.jsonl" --rounds 32 --batch 9000
pixi run --frozen python "$p/graph_nodes.py" --out "$out/graph_nodes.jsonl"
pixi run --frozen python "$p/report.py" --snapshot --out "$out" \
    --data "$out/qualified.jsonl" --graphs "$out/graph_nodes.jsonl"
pixi run --frozen python "$p/inspector.py" --out "$out"
```

[qualify.py](qualify.py) writes each completed measurement before returning a failing status if any comparison lost. Inspect the failures and keep the previous specialist for those cases. A partial run or failed correctness assertion cannot produce the full report. Review [the search workflow](search/README.md) and [prefill experiments](prefill/README.md) for historical candidates. Scripts for additional stress tests and profiling live alongside the measurement tools. Their results require separate runs.

## Rerank a model on the current card

[retune.py](retune.py) uses the public `config=` interface from lesson 08. For example, retest Qwen3 at the crossover and at one intermediate prompt length. Use the environment and temporary output directory above.

```bash
pixi run --frozen python "$p/retune.py" "$out/qwen3.jsonl" \
    --models Qwen3 --ms 32 64 256 384 512 1024
```

Omit both filters for the 70 measured shapes. The script groups identical schedules, checks every distinct compatible preset against the reference, then retimes the automatic choice and the four fastest schedules. The `winner` field gives a name you can pass to `moe_nvfp4`. A replacement must win the paired comparison overall and in each half. If they disagree, the previous choice stays. The script leaves the lesson source unchanged. For a new machine, keep the new results separate from this R9700 table and repeat calibration before interpreting roof fractions.

## Validate the memory counters

The [grid driver](profile_grid.sh) splits each model into a short and a long pass. Each read or write pass has a five-minute timeout. An optional LDS conflict study stopped making progress waiting for a GPU signal during a full-grid run. Its partial samples are excluded.

The [profile wrapper](profile.sh) is specific to the PCI address of GPU 1 on the test host. It uses [scoped profiling clocks](../rdna4-w4a8-prefetch/with_profiling_clocks.py) and restores the profiling state on exit. Do this separately from latency runs. Each command needs a fresh directory for the profiler CSV files.

```bash
bash "$p/profile.sh" stream "$out/known" "$out/stream-profile.jsonl"
bash "$p/profile_grid.sh" "$out/layers" "$out/counters.jsonl"
```

[stream_profile.py](stream_profile.py) reads, writes and copies buffers of 16, 128 and 512 MiB. On the test card `FETCH_SIZE` reported the expected 512 MiB on a copy. Translating `GL2C_EA_WRREQ_sum` and `GL2C_EA_WRREQ_64B_sum` to bytes using the installed SDK's 32-byte and 64-byte request descriptions accounted for only 12.4% of that copy's output. [The control](results/stream-profile.jsonl) retains both observations. Use only the read metric. An earlier unscoped profiler pass returned all zeros and is preserved as `interim-zero.jsonl` in the archive. Ignore the combined traffic fields in that run and the early `interim-scoped.jsonl` trial.

[profile_layer.py](profile_layer.py) marks a whole invocation with a delimiter after the last kernel. It uses exactly the same rotation of checkpoint addresses as the scorecard between profiled calls. [counters.py](counters.py) sorts dispatch IDs, verifies both passes and retains the raw write events for review. It converts `FETCH_SIZE` from KiB to bytes. The read denominator is the minimum layer payload minus the final BF16 output, or `min_bytes - 2 * M * H`. These are GL2 requests. They cannot determine physical DRAM saturation.

[breakdown.py](breakdown.py) replays the stages individually after tracing the selected configuration. It keeps any pairs of operations that reuse sliced scratch together. A stage can have a different cache history in isolation. Use the whole graph to judge speed. The sum of separately measured stages is an estimate. The [diagnostic table](breakdown.py) gives the remaining microseconds after subtracting both isolated projection times from the 85% budget. A negative value means their sum alone exceeds that budget. The columns `target85_useful_tflops` and `target85_issued_tflops` divide the useful and issued projection work by the entire budget. The second includes padding in the selected layouts. Even those rates assume all other stages are free. Compare them to the scale-only register control only where `wmma_only` is true.

[traffic.py](traffic.py) repeats the short cases with more distinct checkpoint addresses. It aims for at least 1 GiB of active weights and scales and limits the total weight allocation to the smaller of 21 GiB and 80% of free memory.

[scale_traffic.py](scale_traffic.py) changes only the addresses of the E4M3FN scale arrays. Both graphs cycle through the same packed weight addresses the same number of times. The first graph reuses the original scales. The second gives each cycle its own copies of both scale arrays, aiming for at least 128 MiB of active scale bytes. The check requires identical output and reports paired timings. A positive `scales_change_pct` means the larger set of scale addresses took longer. It does not identify which cache served a load.
