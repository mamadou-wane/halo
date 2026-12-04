# Wide-head attention

Gemma 4's global layers attend at head_dim 512, past the 256 every flash kernel takes, so SDPA has only its mem-efficient kernel for them. On SM100/SM103, `sdpa_flex_sliding` runs those layers' unmasked calls on Halo's own Triton kernel, `wide_head_attention` (`halo/kernels/wide_head_attention.py`): 4.4x the mem-efficient path at 8,192 tokens and O(S) memory at any length. `HALO_WIDE_HEAD_ATTN=0` turns it off ([Configuration Reference → Environment variables](../reference/configuration-reference.md#environment-variables)).

## What routes where

A call to `flex_sliding_attention` takes the kernel when every condition holds:

- It is a global call SDPA can only run mem-efficient: causal module, no sliding window, no dropout, sinks, softcap or position bias, query/key and value widths equal and above 256.
- It carries no mask and attends causally from the first key over equal query and key lengths. transformers builds no mask for one unpadded document, so a single-document row qualifies and a packed or padded one does not.
- `supports_wide_head_attention` holds on the inputs after the autocast cast: plain bf16 CUDA tensors on an SM100/SM103 GPU, head_dim 512, query heads a multiple of the KV heads.
- `HALO_WIDE_HEAD_ATTN` is on and the run is not deterministic (`torch.are_deterministic_algorithms_enabled()` or `FLASH_ATTENTION_DETERMINISTIC`, which `full_determinism` sets), since the backward accumulates with atomics.

Every other call keeps the path [Sliding-window and wide-head layers on SDPA](flash-attention.md#sliding-window-and-wide-head-layers-on-sdpa) gives it: a packed or padded row runs matmul attention within `MATMUL_GLOBAL_BUDGET_BYTES` and per-document mem-efficient attention past it, and a call the predicate refuses runs matmul attention or mem-efficient SDPA. The kernel takes no `cu_seqlens` yet, so packed documents never reach it. Its output reaches the decoder layer as `[B, S, H, D]` with no weights, as the matmul path's does.

## The kernel

- **Forward:** one program per query head and 64 rows, longest rows first, over 32-key tiles with an online softmax. The output accumulates transposed, `[D, rows]`, so D sits on the MMA's M axis and the wide matmul issues full-rate instructions. It saves the output and a base-2 log-sum-exp, never the scores. A strided input is copied once and backward reads the copy.
- **Backward:** a delta pass, then one dV launch and one dK + dQ launch per 64-key block, each looping over the query blocks and heads that reach it. `head_split` CTAs share a key block, each over `group / head_split` query heads, and reduce their dK/dV partials into fp32 through TMA; dQ adds into fp32 with atomics. Both make the backward non-deterministic. `DEFAULT_CONFIG` splits 4 ways; `HEAD_SPLIT_8_CONFIG` splits 8 and ties it.
- **Compiles:** the sequence length is never specialized and the scale is passed as a float, so each kernel builds one binary per group and head split. Where the kernel runs (not opted out, not deterministic), `warm_flex_sliding_kernels` launches the forward and backward of each global call at load, inside the fence of [`warm_attention_kernels`](flash-attention.md#known-issues), and waits for them, so a failed build or a faulting launch raises there and names the knob.

## Numbers

One B300, 16 query / 2 KV heads, head_dim 512, bf16, forward and backward of one layer's attention:

| Tokens | Mem-efficient SDPA | Matmul path | Kernel |
|---|---|---|---|
| 2,048 | 6.5 ms | 1.6 ms | 1.10 ms |
| 8,192 | 65.9 ms | past its budget | 15.0 ms |
| 16,384 | 241 ms | past its budget | 58.7 ms |
| 32,768 | not measured | past its budget | 233 ms |

The matmul path's budget ends near 4,700 tokens at these heads. The kernel's peak memory runs 0.52 GiB at 2,048 tokens and 4.47 GiB at 32,768, and its output and gradients sit within 2.0e-3 to 2.5e-3 of fp32 at 2,048. The tiles fill most of SM100/SM103's shared memory (223,456 B in the dK + dQ kernel), so the kernel does not run on Hopper or SM120.

`tests/cpu/kernels/test_wide_head_attention.py` checks the kernels under Triton's interpreter against fp32 (Gemma 4's shape and scale, tails, strided, sliced and misaligned inputs, partial gradients, both configs), the kernel behind `sdpa_flex_sliding` against transformers' SDPA attention, what backward holds, and that every length, batch and scale runs the warmed binaries. `tests/cpu/models/test_wide_head_attention_dispatch.py` checks which calls route to it. `tests/gpu/kernels/test_wide_head_attention.py` holds it to fp64 and to mem-efficient SDPA's error at Gemma 4's shape on the GPU, trains a tiny Gemma 4 on it, checks the warm-up leaves no compile and prints timings.
