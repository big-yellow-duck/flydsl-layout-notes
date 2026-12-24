## Mapping the schedules to kernel settings

The selector uses static input geometry and the device architecture. It caches the tile sizes together with the scratch plan. A graph replay can change every expert ID. The histogram, row counts and short-expert decisions stay on the GPU.

* **DIRECT and STRIPS** issue dot products for both projections. The selector picks the number of K16 groups each lane loads. A shorter window allows more lanes to cooperate on a column when K has fewer factors of two. Moving from four groups to one on the 2816-wide Gemma4 gate increases the number of cooperating lanes from four to sixteen. The 2048-wide gates already use a full wave at four groups.
* **BATCHED** groups the gate/up dot products by expert and uses WMMA for down. At very small batches, a shorter K window can help. For some shapes the best grouped window differs from the best direct window.
* **MIXED** sends experts with up to four routes to the dot gate. Busier experts can use the same 48-row WMMA kernel as MEDIUM. Each wave runs only the necessary 16-row bands. Separate dot descriptors are now explicit in the scratch plan. Either a workgroup-local histogram or a global worklist can populate them.
* **MEDIUM** uses the same descriptors for both projections. It avoids the dot launch once enough experts are busy.
* **LONG** uses cooperative down tiles with a separate tail. The gate has its own descriptor height. This lets a 48-row wave gate feed cooperative down before cooperative staging pays off on both projections. The same height determines the allocated descriptor count, GPU indexing and gate launch.

### Search and controls

The [search archive](results/search.json.gz) contains raw measurements, trial recipes and per-file diffs for experimental variants. `runs.results` holds 340 complete schedule timings across the 70 grid points. The first screen considered all six schedules through M=128, BATCHED through 1024, MIXED through 4096, and MEDIUM and LONG throughout. `runs.edges` checks 196 fresh uniform, biased and recorded cases near the transitions. Subsequent experiments keep the same pair of projections, activation and reduction in the timer. The isolated `reduce1` screen measures only reduction.

Several changes stayed in experiments. The 32-row MEDIUM alternative lost 4.7% at the median of 15 cases. Changing the down K windows gave no consistent gain. Moving both partial projections onto a separate short queue lost 1.2–2.3% at the median against the faster of MEDIUM and LONG in the 39-case screen. Reduction widths from 64 to 1024 workers left the existing 768-worker H=2048, top-8 LONG reduction ahead at M=2048 and 8192.

The two rocprofv3 passes use `FETCH_SIZE`, `SQ_WAVES_sum` and `SQ_INSTS_ALL_sum` together, then `WRITE_SIZE` separately. Each pass covers three warmed invocations per configuration. Kernel names, launch geometry, register counts, LDS and scratch must match across passes. On this GPU the read metric derives from GL2 interface requests of 32, 64, 96 and 128 bytes. It includes repeated fetches and does not directly measure physical DRAM bandwidth. [Stage totals](results/stages.csv) sum the counter medians for all dispatches in each stage. The paired latency tables use unprofiled HIP event measurements.
