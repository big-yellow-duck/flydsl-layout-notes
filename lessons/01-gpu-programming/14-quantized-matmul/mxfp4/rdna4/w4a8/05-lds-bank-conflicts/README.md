# 05 · Map FP8 rows to LDS banks

Lesson 05 copies the tuned kernel and selector from 04 and adds `b_lds_layout`. The three settings, `"baseline"`, `"padding"`, and `"padding_swizzle"`, control B when B is staged through LDS. The launcher translates this setting into `B_LDS_PLAN`, which gives the kernel B’s row shape, row strides, and physical row pitch. A keeps its existing row layout. With `right_in_registers=True` the same kernel bypasses the B allocation, and with both register flags enabled it allocates zero operand LDS. The FP8 path always decodes packed weights with the byte LUT. The other config fields come from the earlier lessons and control tile geometry, wave placement, split-K, prefetching, or memory access.

Start with a 32-position K stage. Its compact FP8 row occupies 32 bytes. Padding by eight values increases the stride to 40 bytes. With 4-byte bank words, successive padded row starts advance by ten bank words. Row swizzling exchanges logical row bits 0 and 2 before addressing LDS.

For the swizzled tile, logical channel 1 maps to physical row 4. At K=0 its byte offset is `4 * 40 = 160`. Both the publishing copy and the WMMA fragment read use this layout. The global checkpoint rows retain their original strides.

In TODO 1, set `row_stride` from `stage_k` and the padding. In TODO 2, set the four `row_strides` for row factors `(2,2,2,rows//8)`. The checker verifies all 1,024 offsets in its 32×32 tile. It then runs compact, padded, swizzled, and split-K configurations at `(33,67,96)`, where `C[32,1]=6.5`.

The staging benchmark holds tile geometry fixed while varying the layout. [Matched staging measurements](../results/README.md#lds-layouts-and-repacking)

[Practice](practice.py) · [Worked solution](solution.py)

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/05-lds-bank-conflicts/practice.py
pixi run python lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/05-lds-bank-conflicts/solution.py
```

Where does logical row 4 start after swizzling?

<details><summary>Answer</summary>

Physical row 1, at byte 40.

</details>

[Previous](../04-tune-matmul/README.md) · [RDNA 4 W4A8](../README.md) · [Next](../06-repacked-weights/README.md)
