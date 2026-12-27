<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: Gemma RMSNorm raises NotImplementedError at both Kunlun sgl_kernel entry points

## Bug Description

**Priority P1** · Baseline [`48e3645`](https://github.com/QIW9/sglang-kunlun/commit/48e36458a976ad3895748a6d138fce9fc1cb52ce) · [`sglang_kunlun/bootstrap/sgl_kernel_stub.py`](https://github.com/QIW9/sglang-kunlun/blob/48e36458a976ad3895748a6d138fce9fc1cb52ce/sglang_kunlun/bootstrap/sgl_kernel_stub.py)

Warm-up of a reduced Qwen3-Next configuration on P800 fails at its first Gemma normalization call. The plugin binds ordinary RMSNorm only. Both `gemma_rmsnorm` and `gemma_fused_add_rmsnorm` reach placeholders in `sgl_kernel` and `sgl_kernel.elementwise`.

## Steps to Reproduce

Use this baseline to isolate the failure [`fix/kunlun-sgl-kernel-activation-exports`](https://github.com/QIW9/sglang-kunlun/tree/48e36458a976ad3895748a6d138fce9fc1cb52ce).

Use a clean temporary checkout with the Kunlun runtime and load the plugin from that checkout. With origin pointing at this fork, check out the baseline and copy only the regression test.

```bash
git fetch origin fix/kunlun-sgl-kernel-activation-exports fix/kunlun-gemma-rmsnorm
git switch --detach origin/fix/kunlun-sgl-kernel-activation-exports
git show origin/fix/kunlun-gemma-rmsnorm:test/test_kunlun_gemma_norm.py > test/test_kunlun_gemma_norm.py
python -m pytest -q test/test_kunlun_gemma_norm.py
```

Use seed 770 to generate two 4 × 2048 tensors. Set the scale to a linear ramp from −1 to 1 and epsilon to 1e-5. Exercise both functions through each module in FP16 and BF16. All eight combinations fail on the baseline.

## Expected Behavior

The standalone call should allocate a distinct result and preserve its input. The residual call should store the pre-normalization sum in residual and the normalized output in x, then return None. Both paths should apply 1 + weight without changing weight.

## Additional Context

Both module imports succeed. The missing binding only becomes visible at invocation. A reduced configuration with dummy weights reaches this call during warm-up without the full checkpoint.

Gemma stores the scale as an offset from one. Applying ordinary RMSNorm scaling would change the output. Later layers also consume the saved residual sum.

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

See the regression test in [`test/test_kunlun_gemma_norm.py`](https://github.com/QIW9/sglang-kunlun/blob/130355d134d3c6e70d11b1388fa257a876ca4ed2/test/test_kunlun_gemma_norm.py).
