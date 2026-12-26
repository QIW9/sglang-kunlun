<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][MoE] Select the Kunlun operator during grouped gate dispatch

## PR Description

[Related issue description and reproduction](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B18/issue.en.md) · [`0bdfbd6`](https://github.com/QIW9/sglang-kunlun/commit/0bdfbd696cd0c7671103ba1b084348ee5d142809) · [`fix/kunlun-moe-route-weights...fix/kunlun-grouped-router-backend`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-moe-route-weights...fix/kunlun-grouped-router-backend)

The diff starts at [`fix/kunlun-moe-route-weights`](https://github.com/QIW9/sglang-kunlun/tree/9649bfa73f7d7461b1a8e1d9c5f8c60c3f92eb63). When submitting individually, land its prerequisites first.

<!-- FIX #xxxx -->
<!-- Replace the placeholder with the assigned issue number and remove the comment delimiters when submitting. -->

### Problem and impact

For a correction bias with multiple groups, a single routed slot or fused shared experts, `select_experts` can still enter FlashInfer. The observed `BackendSupportedError` reports `fused_topk_deepseek does not support compute capability 80`. Disabling the FlashInfer environment flag alone did not prevent this dispatch.

Use select_experts to reach the upstream dispatcher. Calling the underlying operator directly bypasses the failing backend choice.

### Implementation

Choose the Kunlun grouped operator ahead of CUDA-specific dispatch for biased configurations with one to eight routed slots and at most 512 experts. Preserve the dedicated single-group 384-expert path. Append logical shared IDs and weights before the existing post-processing step.

- [`sglang_kunlun/hooks/layers/moe/topk.py`](https://github.com/QIW9/sglang-kunlun/blob/0bdfbd696cd0c7671103ba1b084348ee5d142809/sglang_kunlun/hooks/layers/moe/topk.py)
- [`test/test_kunlun_grouped_backend.py`](https://github.com/QIW9/sglang-kunlun/blob/0bdfbd696cd0c7671103ba1b084348ee5d142809/test/test_kunlun_grouped_backend.py)

### Test environment and commands

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

These commands assume a clean checkout with this fork as `origin` and a configured Kunlun runtime and plugin.

```bash
git fetch origin fix/kunlun-moe-route-weights fix/kunlun-grouped-router-backend
git switch --detach origin/fix/kunlun-grouped-router-backend
pre-commit run --from-ref origin/fix/kunlun-moe-route-weights --to-ref HEAD
pytest -q test/test_kunlun_grouped_backend.py
pytest -q test
```

### Validation results

On the P800 host, `pytest -q test` passed all 33 tests on this branch. In a separate PyTorch 2.9.0 CPU environment, 1 passed and 32 skipped for device or optional dependency requirements.

- The initial eight device cases reproduced the failure. With single-slot and shared-slot coverage, all 20 new cases pass. Inputs cover zero and four tokens, both normalization modes and explicit or default scaling.
- A separate sweep checked eight configurations with zero, one and two shared experts. All 24 matched expert sets, routed weight sums and shared columns.

### Compatibility and limits

Unbiased and out-of-range cases retain their previous paths. The checks cover local weights and logical IDs. DeepEP cross-process remapping and large-model expert parallelism were not exercised.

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
