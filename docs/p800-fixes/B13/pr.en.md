<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][Attention] Read populated pages during prefill with cross-layer KV sharing

## PR Description

[Related issue description and reproduction](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B13/issue.en.md) · [`c57860f`](https://github.com/QIW9/sglang-kunlun/commit/c57860f8c269e0ac640787774ab8c2248682e5b4) · [`fix/kunlun-prefill-causality...fix/kunlun-shared-kv-prefill`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-prefill-causality...fix/kunlun-shared-kv-prefill)

The diff starts at [`fix/kunlun-prefill-causality`](https://github.com/QIW9/sglang-kunlun/tree/17781e120407bd6f169657652243475038477718). When submitting individually, land its prerequisites first.

<!-- FIX #xxxx -->
<!-- Replace the placeholder with the assigned issue number and remove the comment delimiters when submitting. -->

### Problem and impact

When a previous layer has populated KV, the current layer can pass only Q with `k=v=None` and `save_kv_cache=False`. `KunlunAttentionBackend.forward_extend` calls `contiguous()` on a missing key before choosing the read path. This raises `AttributeError` on both the first chunk and a chunk with a 128-token prefix.

Upstream RadixAttention permits cross-layer KV sharing. Gemma3n shared layers pass None for both K and V after an earlier layer writes the pages.

### Implementation

Check for a missing key and compare the original total Q and KV lengths before preparing tensors. Read physical pages for shared layers and prefix hits. Only make raw tensors contiguous, reshape and pad values in the direct path. Preserve B3’s handling of causal visibility.

- [`sglang_kunlun/hooks/layers/attention/kunlun_backend.py`](https://github.com/QIW9/sglang-kunlun/blob/c57860f8c269e0ac640787774ab8c2248682e5b4/sglang_kunlun/hooks/layers/attention/kunlun_backend.py)
- [`test/test_kunlun_prefill_causality.py`](https://github.com/QIW9/sglang-kunlun/blob/c57860f8c269e0ac640787774ab8c2248682e5b4/test/test_kunlun_prefill_causality.py)

### Test environment and commands

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

These commands assume a clean checkout with this fork as `origin` and a configured Kunlun runtime and plugin.

```bash
git fetch origin fix/kunlun-prefill-causality fix/kunlun-shared-kv-prefill
git switch --detach origin/fix/kunlun-shared-kv-prefill
pre-commit run --from-ref origin/fix/kunlun-prefill-causality --to-ref HEAD
pytest -q test/test_kunlun_prefill_causality.py
pytest -q test
```

### Validation results

On the P800 host, `pytest -q test` passed all 13 tests on this branch. In a separate PyTorch 2.9.0 CPU environment, 1 passed and 12 skipped for device or optional dependency requirements.

- Both new shared cases previously raised at `k.contiguous()`. Outputs with zero and 128 prefix tokens now match the analytic result with relative and absolute tolerances of 0.002.
- All eight device operator cases pass across ordinary decoder, shared, encoder-only and cross-attention paths.

### Compatibility and limits

Based on `fix/kunlun-prefill-causality`. Coverage is the regular MHA interface with prepopulated pages. The full Gemma3n model, MLA and every sliding-window layout were outside this run.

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
