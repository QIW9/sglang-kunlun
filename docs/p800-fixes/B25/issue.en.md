<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: Direct activation imports from sgl_kernel raise at call time

## Bug Description

**Priority P1** · Baseline [`10c6a5b`](https://github.com/QIW9/sglang-kunlun/commit/10c6a5be2c6f336c9b7d8e087da1620fa530b2f3) · [`sglang_kunlun/bootstrap/sgl_kernel_stub.py`](https://github.com/QIW9/sglang-kunlun/blob/48e36458a976ad3895748a6d138fce9fc1cb52ce/sglang_kunlun/bootstrap/sgl_kernel_stub.py)

B23 covers the JIT path. Three attributes on both `sgl_kernel` and `sgl_kernel.elementwise` still resolve to placeholders. Imports succeed but the first call raises NotImplementedError.

## Steps to Reproduce

Use this baseline to isolate the failure [`fix/kunlun-gelu-relu-activations`](https://github.com/QIW9/sglang-kunlun/tree/10c6a5be2c6f336c9b7d8e087da1620fa530b2f3).

In a separate clean checkout, extract only the new test into the baseline. Use the Kunlun runtime and load the plugin from that checkout.

```bash
git fetch origin fix/kunlun-gelu-relu-activations fix/kunlun-sgl-kernel-activation-exports
git switch --detach origin/fix/kunlun-gelu-relu-activations
git show origin/fix/kunlun-sgl-kernel-activation-exports:test/test_kunlun_activation_exports.py > test/test_kunlun_activation_exports.py
python -m pytest -q test/test_kunlun_activation_exports.py
```

After plugin loading, retrieve gelu_and_mul, gelu_tanh_and_mul and relu2 from each module. Supply FP16 input of shape [3, 256]. Compare allocated and caller-provided destinations.

## Expected Behavior

All six calls should match the FP32 reference after casting, preserve their input and return the supplied output object when present.

## Additional Context

The XPU activation branch in SGLang 0.5.14 imports both gated GELU functions directly. Squared ReLU is checked separately as a direct compatibility call.

The XPU activation branch in SGLang 0.5.14 imports both gated GELU functions directly. Squared ReLU is checked separately as a direct compatibility call.

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

See the regression test in [`test/test_kunlun_activation_exports.py`](https://github.com/QIW9/sglang-kunlun/blob/48e36458a976ad3895748a6d138fce9fc1cb52ce/test/test_kunlun_activation_exports.py).
