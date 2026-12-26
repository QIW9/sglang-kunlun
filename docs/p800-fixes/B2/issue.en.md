<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: Equal-width K/V buffers fail the first reshape_and_cache call

## Bug Description

**Priority P0** · Baseline [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) · [`sglang_kunlun/hooks/mem_cache/kunlun_pools.py`](https://github.com/QIW9/sglang-kunlun/blob/6b45561853e4d140640b159d0393c95716668d1e/sglang_kunlun/hooks/mem_cache/kunlun_pools.py)

After Qwen3-0.6B loads, both ranks fail the first forward pass with `Tensor key_cache has wrong dim! Expected 4`. Equal-width K/V buffers have three dimensions while writes and paged reads require four. Flattening an existing unequal-width cache also mixes heads with page offsets, and allocator offload fails with a TypeError on `mamba_indices`.

## Steps to Reproduce

Point `MODEL` at a local Qwen3-0.6B directory. Use the plugin entry point to get past the standard launcher’s argument parsing.

```bash
source setup_env.sh
export XPU_VISIBLE_DEVICES=0,1 CUDA_VISIBLE_DEVICES=0,1
unset SGLANG_PLATFORM SGLANG_USE_XPU
python -m sglang_kunlun.launch \
  --model-path "$MODEL" --host 127.0.0.1 --port 31027 \
  --tp-size 2 --context-length 4096 --max-running-requests 16 \
  --mem-fraction-static 0.35 --random-seed 42 --dtype float16 \
  --max-total-tokens 32768 --attention-backend kunlun --disable-overlap-schedule \
  --disable-cuda-graph --disable-radix-cache
```

Observe the first write on each rank. For offload, create a two-layer pool with four heads and widths 128/64. Write distinct values to slots 128, 255 and 256, call the allocator’s `get_cpu_copy` and compare each head.

## Expected Behavior

Both width configurations should expose four-dimensional buffers with block zero reserved. Offload and restore should preserve every head in the selected slots across layers and leave other slots untouched.

## Additional Context

At a page size of 128 the original shape is `[32896, 4, 128]`. The required shape `[257, 4, 128, 128]` has the same element count. Related to defect 2 in upstream [#36](https://github.com/baidu-baige/sglang-kunlun/issues/36). This reproduction uses main and P800.

The allocator passes a keyword to the MHA offload method. A layout fix must also preserve this interface and the mapping for noncontiguous slots.

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

See the regression test in [`test/test_kunlun_paged_kv.py`](https://github.com/QIW9/sglang-kunlun/blob/48eea544d7a12d82e0cea78066994c4c489b9974/test/test_kunlun_paged_kv.py).
