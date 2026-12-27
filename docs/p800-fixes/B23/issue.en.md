<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: Gated GELU and squared ReLU still enter CUDA JIT compilation on Kunlun

## Bug Description

**Priority P1** · Baseline [`f483784`](https://github.com/QIW9/sglang-kunlun/commit/f483784ab175e40e397673edc07106c2641f8410) · [`sglang_kunlun/kernels/kernel_ops.py`](https://github.com/QIW9/sglang-kunlun/blob/10c6a5be2c6f336c9b7d8e087da1620fa530b2f3/sglang_kunlun/kernels/kernel_ops.py)

The plugin replaces SiLU, but three other functions in `sglang.jit_kernel.activation` still dispatch to the original JIT. On this host the first GELU call starts a CUDA build that fails before the activation can return.

## Steps to Reproduce

Use this baseline to isolate the failure [`fix/kunlun-moe-filtered-swiglu`](https://github.com/QIW9/sglang-kunlun/tree/f483784ab175e40e397673edc07106c2641f8410).

In a separate clean checkout, extract only the new test into the baseline. Use the Kunlun runtime and load the plugin from that checkout.

```bash
git fetch origin fix/kunlun-moe-filtered-swiglu fix/kunlun-gelu-relu-activations
git switch --detach origin/fix/kunlun-moe-filtered-swiglu
git show origin/fix/kunlun-gelu-relu-activations:test/test_kunlun_gelu_relu.py > test/test_kunlun_gelu_relu.py
python -m pytest -q test/test_kunlun_gelu_relu.py
```

Use FP16 input of shape [5, 256] for exact GELU, its tanh approximation and squared ReLU. Repeat with 3D and zero-row tensors, BF16 and FP32. The filtered cases use steps 1 and 3.

## Expected Behavior

Gated outputs should have width 128 and squared ReLU should retain width 256. Compare against FP32 reference values cast to the target type. Preserve the input and reuse a supplied destination.

## Additional Context

On a follow-up build, nvcc rejected the host compiler. The error text depends on the toolchain. Check whether execution reaches CUDA compilation.

On a follow-up build, nvcc rejected the host compiler. The error text depends on the toolchain. Check whether execution reaches CUDA compilation.

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

See the regression test in [`test/test_kunlun_gelu_relu.py`](https://github.com/QIW9/sglang-kunlun/blob/10c6a5be2c6f336c9b7d8e087da1620fa530b2f3/test/test_kunlun_gelu_relu.py).
