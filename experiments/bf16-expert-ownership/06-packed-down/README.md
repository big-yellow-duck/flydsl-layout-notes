# Store eight down values per lane

This [candidate](solution.py) transposes the down multiplication within the gfx11 WMMA tile. Each lane owns one row and eight channels of one parity. Channel 83 goes to scratch column 89. The slot reduction restores channel 83 and produces 5.28125 in the example.

At 6,144 random tokens the second [counter sample](counters.csv) shows 372.2 million down instructions for prefill 05 and 279.1 million after packing. Reduction instructions rose from 49.5 million to 71.6 million. The [screen](../screening.csv) lost at 1,024 balanced tokens on FlyDSL 0.4.1. On 0.5.5 the 3,072 skewed case had a lower median but won only five of eleven pairs. The longer comparison and [bitwise scratch check](../check_packed_down.py) are pending.

[Profiler metadata](counters.json) · [Experiments](../README.md)
