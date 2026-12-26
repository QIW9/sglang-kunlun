# [Bug][P0] Equal-width K/V buffers fail the first reshape_and_cache call

## Bug description

After Qwen3-0.6B loads, both ranks fail the first forward pass with `Tensor key_cache has wrong dim! Expected 4`. Equal-width K/V buffers have three dimensions while writes and paged reads require four. Flattening an existing unequal-width cache also mixes heads with page offsets, and allocator offload fails with a TypeError on `mamba_indices`.

## Steps to reproduce

Point `MODEL` at a local Qwen3-0.6B directory. Use the plugin entry point to get past the standard launcher’s argument parsing.

```bash
source setup_env.sh
unset SGLANG_PLATFORM SGLANG_USE_XPU
python -m sglang_kunlun.launch \
  --model-path "$MODEL" --host 127.0.0.1 --port 31027 \
  --tp-size 2 --context-length 4096 --max-running-requests 16 \
  --mem-fraction-static 0.35 --random-seed 42 --dtype float16 \
  --max-total-tokens 32768 --attention-backend kunlun --disable-overlap-schedule \
  --disable-cuda-graph --disable-radix-cache
```

Observe the first write on each rank. For offload, create a two-layer pool with four heads and widths 128/64. Write distinct values to slots 128, 255 and 256, call the allocator’s `get_cpu_copy` and compare each head.

## Expected behavior

Both width configurations should expose four-dimensional buffers with block zero reserved. Offload and restore should preserve every head in the selected slots across layers and leave other slots untouched.

## Additional context

At a page size of 128 the original shape is `[32896, 4, 128]`. The required shape `[257, 4, 128, 128]` has the same element count. Related to defect 2 in upstream [#36](https://github.com/baidu-baige/sglang-kunlun/issues/36). This reproduction uses main and P800.

Baseline [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e). The test host has two P800 OAM devices, driver 5.0.21.43, SGLang 0.5.14, PyTorch 2.9.0 with torch_xmlir, kunlun_ops 0.1.204 and xspeedgate_ops 1.4.0.
