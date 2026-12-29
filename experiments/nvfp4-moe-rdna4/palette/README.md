# Prepared dequantization tables on gfx1201

This experiment reuses the [RDNA 3 route traces](../../nvfp4-moe-rdna3/README.md) to test preparing a lookup table once per weight bank. The [table builders](palettes.py) and [decode variants](direct.py) compare table reads with arithmetic reconstruction of E2M1 values. Keep preparation and resident execution separate when comparing latency.

The [ten short decode traces](results/decode-latency.csv) show why removing the build from the hot path is insufficient. At M=1 the split table took 91.81 µs including preparation and 36.54 µs resident. Inline conversion took 25.52 µs. [Retuning both sides](results/retuned-gpu1.csv) produced isolated wins on six of ten recorded traces and none of the four uniform Qwen4 cases. No table passed across the intended domain. Lesson 08 and the vLLM draft keep inline decode.

[Raw trials](results/) include incomplete screens from the paused search. Count only completed comparisons for the reported cases. The [WMMA experiment](wmma_table.py) is exploratory.
