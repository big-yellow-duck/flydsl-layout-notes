# Medium M · General

One wave owns an 80 × 32 output tile. With 80 live rows the wave can use five
16-row WMMA fragments. Keep A in registers and stage the decoded B tile once
for all five. The grid has 160 workgroups and needs no split-K reduction.

[08 · Reuse one scale across four words](08-shared-scales/README.md) · [Compare the three branches](../README.md) · [Timings](../results/dense-branches.md)
