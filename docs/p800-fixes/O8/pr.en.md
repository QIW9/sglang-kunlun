<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Kernel][Attention] Optionally fuse Qwen3 QKV split, RMSNorm and NeoX RoPE

## PR Description

[Related issue description and reproduction](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/O8/issue.en.md) · [`04d616e`](https://github.com/QIW9/sglang-kunlun/commit/04d616ef6a40a75fc82925f6a5c2d742fb09954d) · [`integration/p800-core...perf/kunlun-qwen3-fused-rope`](https://github.com/QIW9/sglang-kunlun/compare/integration/p800-core...perf/kunlun-qwen3-fused-rope)

The diff starts at [`integration/p800-core`](https://github.com/QIW9/sglang-kunlun/tree/c63ca664e4bf7d3c26849a24874c94abe7724b86). When submitting individually, land its prerequisites first.

<!-- FIX #xxxx -->
<!-- Replace the placeholder with the assigned issue number and remove the comment delimiters when submitting. -->

### Problem and impact

QKV projection is followed by a split, two RMSNorm calls and rotary embedding. Dispatching these separately adds work on each small decode step. The 2D cache also differs from the layout expected by the fused Kunlun operator.

The packed table adds 40 MiB at 40,960 positions. A single short comparison cannot predict gains at other loads or on other models.

### Implementation

Expand cosine and sine into separate planes of a [2, 1, positions, 128] FP32 table. Reuse it by source identity and version. Avoid table creation during capture. Disable fusion for the layer after an operator failure and return to native execution.

- [`sglang_kunlun/hooks/models/__init__.py`](https://github.com/QIW9/sglang-kunlun/blob/04d616ef6a40a75fc82925f6a5c2d742fb09954d/sglang_kunlun/hooks/models/__init__.py)
- [`sglang_kunlun/hooks/models/qwen3.py`](https://github.com/QIW9/sglang-kunlun/blob/04d616ef6a40a75fc82925f6a5c2d742fb09954d/sglang_kunlun/hooks/models/qwen3.py)
- [`test/test_kunlun_qwen3_fusion.py`](https://github.com/QIW9/sglang-kunlun/blob/04d616ef6a40a75fc82925f6a5c2d742fb09954d/test/test_kunlun_qwen3_fusion.py)

### Test environment and commands

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

These commands assume a clean checkout with this fork as `origin` and a configured Kunlun runtime and plugin.

```bash
git fetch origin integration/p800-core perf/kunlun-qwen3-fused-rope
git switch --detach origin/perf/kunlun-qwen3-fused-rope
pre-commit run --from-ref origin/integration/p800-core --to-ref HEAD
pytest -q test/test_kunlun_qwen3_fusion.py
pytest -q test
```

### Validation results

On the P800 host, `pytest -q test` passed all 39 tests on this branch. In a separate PyTorch 2.9.0 CPU environment, 19 passed and 20 skipped for device or optional dependency requirements.

The branch includes eight device comparisons and five packing, cache and fallback tests. Each setting on the optimization integration matched 44/44 CPU references. With eight rows, 128 input tokens and 32 generated tokens, two warmups and nine timed requests produced 72 matching timed sequences. Median request latency fell from 171.28 ms to 158.28 ms.

### Compatibility and limits

Serving coverage is limited to this two-device workload. The hook targets 8 or 16 local query heads, four KV heads and width 128 with NeoX layout. Other shapes, unversioned caches and quantized layers retain the native path.

---

## Checklist (Required)

- [x] All code changes pass the [`pre-commit`](https://github.com/baidu-baige/sglang-kunlun/blob/main/CONTRIBUTING.md) checks.
- [x] Commits are signed off using `git commit -s`.
- [x] The PR title is properly classified (see below).

---

## PR Type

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
