<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][MoE] Preserve sigmoid weights when grouped routing disables normalization

## PR Description

[Related issue description and reproduction](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B15/issue.en.md) · [`9649bfa`](https://github.com/QIW9/sglang-kunlun/commit/9649bfa73f7d7461b1a8e1d9c5f8c60c3f92eb63) · [`main...fix/kunlun-moe-route-weights`](https://github.com/QIW9/sglang-kunlun/compare/main...fix/kunlun-moe-route-weights)

<!-- FIX #xxxx -->
<!-- Replace the placeholder with the assigned issue number and remove the comment delimiters when submitting. -->

### Problem and impact

`grouped_topk` ignores `renormalize=False`. The expert IDs are correct, but row normalization changes each expert’s contribution to the output. On a fixed example, every weight is 0.375 instead of 0.75. The call completes without an error.

Comparing expert IDs alone misses the failure. Compare weights at the same IDs and retain a normalized control on the same input.

### Implementation

Keep the expert IDs selected by the Kunlun operator and its result for normalized routing. For unnormalized routing, gather the original logits at those IDs, compute FP32 sigmoid and apply the scale once. A preparatory commit handles formatting and retains operator registration in the same module. The functional change and tests follow separately.

- [`sglang_kunlun/kernels/kernel_ops.py`](https://github.com/QIW9/sglang-kunlun/blob/9649bfa73f7d7461b1a8e1d9c5f8c60c3f92eb63/sglang_kunlun/kernels/kernel_ops.py)
- [`test/test_kunlun_grouped_weights.py`](https://github.com/QIW9/sglang-kunlun/blob/9649bfa73f7d7461b1a8e1d9c5f8c60c3f92eb63/test/test_kunlun_grouped_weights.py)

### Test environment and commands

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

These commands assume a clean checkout with this fork as `origin` and a configured Kunlun runtime and plugin.

```bash
git fetch origin main fix/kunlun-moe-route-weights
git switch --detach origin/fix/kunlun-moe-route-weights
pre-commit run --from-ref origin/main --to-ref HEAD
pytest -q test/test_kunlun_grouped_weights.py
pytest -q test
```

### Validation results

On the P800 host, `pytest -q test` passed all 13 tests on this branch. In a separate PyTorch 2.9.0 CPU environment, 1 passed and 12 skipped for device or optional dependency requirements.

- Four of eight new cases failed before the change. All eight now pass. They cover 64, 128 and 256 experts, top-k of 2, 4 and 8 and scales of 1.0, 1.5 and 0.75.
- Check both entry points, tied scores, negative biases, empty inputs and normalized controls. Assert IDs and weights separately.

### Compatibility and limits

The change targets grouped sigmoid routing with a correction bias. The dedicated single-group, 384-expert Kimi interface uses different scaling rules, covered by B19.

---

## Checklist (Required)

- [x] All code changes pass the [`pre-commit`](https://github.com/baidu-baige/sglang-kunlun/blob/main/CONTRIBUTING.md) checks.
- [x] Commits are signed off using `git commit -s`.
- [x] The PR title is properly classified (see below).

---

## PR Type

- `[Bugfix]` – Bug fixes
- `[Kernel]` – Kernel shims and operator implementations
- `[MoE]` – Mixture-of-experts routing and token dispatch

---

<details>
<summary><b>Detailed Checklist (Click to Expand)</b></summary>

<p>Thank you for contributing to <b>SGLang Kunlun</b>!
To help us maintain high code quality and streamline the review process, please ensure your PR meets the following requirements.</p>

<h3>1. Code Quality</h3>

<ul>
    <li>All linting and formatting checks pass (<code>pre-commit</code>).</li>
    <li>The code is well-structured and sufficiently documented.</li>
    <li>The change is designed with maintainability and readability in mind.</li>
</ul>

<h3>2. Testing</h3>

<ul>
    <li>Relevant unit tests are added or updated.</li>
    <li>Integration tests are included when applicable.</li>
    <li>Existing tests continue to pass.</li>
</ul>

<h3>3. DCO Compliance</h3>

<p>This project follows the
<a href="https://github.com/baidu-baige/sglang-kunlun/blob/main/DCO">Developer Certificate of Origin (DCO)</a>.</p>

<ul>
    <li>All commits include a <code>Signed-off-by:</code> line.</li>
    <li>Use <code>git commit -s</code> to automatically add the sign-off.</li>
</ul>

<h3>4. Review Expectations</h3>

<p>During the review process, maintainers may take the following steps.</p>

<ul>
    <li>Request code refactoring or additional tests.</li>
    <li>Ask for clarifications on design decisions.</li>
    <li>Suggest performance, stability, or maintainability improvements.</li>
</ul>

<p>We appreciate your patience and collaboration throughout the review process!</p>

</details>
