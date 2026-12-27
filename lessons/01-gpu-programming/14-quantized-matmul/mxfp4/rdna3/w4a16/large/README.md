# Large M · Pipeline

A 256 × 128 output tile spans two waves along M and four along N.
The waves share A and B in LDS. Each workgroup covers 128 columns, giving
40 workgroups for this projection. The K loop has 80 stages of 64 weights.

[08 · Decode ahead of WMMA](08-prefetched-words/README.md) · [Compare the three branches](../README.md) · [Timings](../results/dense-branches.md)
