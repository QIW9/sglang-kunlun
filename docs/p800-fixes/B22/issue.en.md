<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# bug: Kunlun gated SiLU asserts when MoE supplies expert IDs

## Bug Description

**Priority P1** · Baseline [`9649bfa`](https://github.com/QIW9/sglang-kunlun/commit/9649bfa73f7d7461b1a8e1d9c5f8c60c3f92eb63) · [`sglang_kunlun/kernels/kernel_ops.py`](https://github.com/QIW9/sglang-kunlun/blob/f483784ab175e40e397673edc07106c2641f8410/sglang_kunlun/kernels/kernel_ops.py)

The `silu_and_mul` implementation rejects expert filtering. Calls with per-token or per-block IDs stop at an assertion before computing the activation.

## Steps to Reproduce

Use this baseline to isolate the failure [`fix/kunlun-moe-route-weights`](https://github.com/QIW9/sglang-kunlun/tree/9649bfa73f7d7461b1a8e1d9c5f8c60c3f92eb63).

In a separate clean checkout, extract only the new test into the baseline. Use the Kunlun runtime and load the plugin from that checkout.

```bash
git fetch origin fix/kunlun-moe-route-weights fix/kunlun-moe-filtered-swiglu
git switch --detach origin/fix/kunlun-moe-route-weights
git show origin/fix/kunlun-moe-filtered-swiglu:test/test_kunlun_filtered_swiglu.py > test/test_kunlun_filtered_swiglu.py
python -m pytest -q test/test_kunlun_filtered_swiglu.py
```

Use five input rows and prefill the output with -123. Set expert_step=2 and expert_ids=[-1, 4, -1]. Repeat with steps 1 and 8 for per-row and fully skipped inputs.

## Expected Behavior

Only rows three and four should receive SiLU(gate) times up. Other rows including the partial tail must retain their original values. Unfiltered calls should still use the fused operator.

## Additional Context

Expert -1 marks skipped rows. Tests check output identity as well as element values.

Expert -1 marks skipped rows. Tests check output identity as well as element values.

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

See the regression test in [`test/test_kunlun_filtered_swiglu.py`](https://github.com/QIW9/sglang-kunlun/blob/f483784ab175e40e397673edc07106c2641f8410/test/test_kunlun_filtered_swiglu.py).
