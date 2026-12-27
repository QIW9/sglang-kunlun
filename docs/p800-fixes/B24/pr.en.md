<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][Attention] Honor per-layer score scaling in prefill, decode and verification

## PR Description

[Related issue description and reproduction](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B24/issue.en.md) · [`9129260`](https://github.com/QIW9/sglang-kunlun/commit/912926057334968e457f52c61aad50a130ed62af) · [`fix/kunlun-mixed-batch-metadata...fix/kunlun-attention-scale`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-mixed-batch-metadata...fix/kunlun-attention-scale)

The diff starts at [`fix/kunlun-mixed-batch-metadata`](https://github.com/QIW9/sglang-kunlun/tree/9557b94446119a8316a4442588ca0852ca18a91a). When submitting individually, land its prerequisites first.

<!-- FIX #xxxx -->
<!-- Replace the placeholder with the assigned issue number and remove the comment delimiters when submitting. -->

### Problem and impact

When layer.scaling differs from the inverse square root of the head width, Kunlun MHA still uses the default coefficient. Output shapes and types look normal while attention probabilities change.

The prefill operator multiplies its built-in coefficient by alpha. Passing the absolute coefficient there would apply scaling twice.

### Implementation

Compute `alpha = scale / default_scale` for both prefill paths. Use absolute scales for decode and speculative calls. Preserve operator defaults when the layer supplies no scale.

- [`sglang_kunlun/hooks/layers/attention/kunlun_backend.py`](https://github.com/QIW9/sglang-kunlun/blob/912926057334968e457f52c61aad50a130ed62af/sglang_kunlun/hooks/layers/attention/kunlun_backend.py)
- [`test/test_kunlun_attention_scale.py`](https://github.com/QIW9/sglang-kunlun/blob/912926057334968e457f52c61aad50a130ed62af/test/test_kunlun_attention_scale.py)

### Test environment and commands

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

These commands assume a clean checkout with this fork as `origin` and a configured Kunlun runtime and plugin.

```bash
git fetch origin fix/kunlun-mixed-batch-metadata fix/kunlun-attention-scale
git switch --detach origin/fix/kunlun-attention-scale
pre-commit run --from-ref origin/fix/kunlun-mixed-batch-metadata --to-ref HEAD
pytest -q test/test_kunlun_attention_scale.py
pytest -q test
```

### Validation results

On the P800 host, `pytest -q test` passed all 29 tests on this branch. In a separate PyTorch 2.9.0 CPU environment, 1 passed and 28 skipped for device or optional dependency requirements.

Five default-scale tests passed and all five custom-scale tests failed before the change. All ten now pass with absolute and relative tolerances of 0.002. On the B24 integration, ordinary and mixed scheduling each matched CPU on 44/44 outputs. A separate mixed comparison matched 21/21.

### Compatibility and limits

Numerical assertions cover FP16 MHA. Serving checks exercise ordinary scales. MLA and full models with custom scales remain untested.

---

## Checklist (Required)

- [x] All code changes pass the [`pre-commit`](https://github.com/baidu-baige/sglang-kunlun/blob/main/CONTRIBUTING.md) checks.
- [x] Commits are signed off using `git commit -s`.
- [x] The PR title is properly classified (see below).

---

## PR Type

- `[Bugfix]` – Bug fixes
- `[Kernel]` – Kernel shims and operator implementations
- `[Attention]` – Attention backends and KV-cache access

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
