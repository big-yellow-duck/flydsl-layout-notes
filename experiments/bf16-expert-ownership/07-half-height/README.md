# Compute half a tile for a short tail

This [candidate](solution.py) builds on [packed down](../06-packed-down/README.md). A workgroup with at most half a tile of rows halves its compute height if every row wave still has a full WMMA tile.

At 6,144 balanced tokens each expert has 192 rows. The workgroup for the last 64 rows can avoid computing 64 padding rows. The [screen](../screening.csv) on 0.4.1 improved the packed graph from 21.567 to 20.090 ms there but regressed from 13.684 to 13.804 ms on 3,072 balanced tokens. The [counters](counters.csv) compare the combined candidate with prefill 05 and vLLM. The screen includes the packed-only control.

[Profiler metadata](counters.json) · [Experiments](../README.md)
