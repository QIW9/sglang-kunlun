<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Attention] Accept an empty index dimension in the Kunlun MLA pool

## PR Description

[Related issue description and reproduction](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B27/issue.en.md) · [`0031e48`](https://github.com/QIW9/sglang-kunlun/commit/0031e48cc00f9e773b3c3bea2a4d89d976d4f434) · [`fix/kunlun-paged-kv-layout...fix/kunlun-mla-pool-init`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-paged-kv-layout...fix/kunlun-mla-pool-init)

The diff starts at [`fix/kunlun-paged-kv-layout`](https://github.com/QIW9/sglang-kunlun/tree/48eea544d7a12d82e0cea78066994c4c489b9974). When submitting individually, land its prerequisites first.

<!-- FIX #xxxx -->
<!-- Replace the placeholder with the assigned issue number and remove the comment delimiters when submitting. -->

### Problem and impact

The out-of-tree pool factory passes `index_head_dim=None` even when DSA indexing is disabled. The inherited constructor of the Kunlun MLA pool has no such keyword. A reduced DeepSeek-V2-Lite-Chat configuration fails before warm-up with `TypeError: MLATokenToKVPool.__init__() got an unexpected keyword argument 'index_head_dim'`.

Constructing the base class with the keyword omitted misses the failure. Passing None explicitly matches the platform factory.

### Implementation

Add a keyword-only `index_head_dim` argument to `KunlunMLATokenToKVPool`. For None, pass all remaining arguments unchanged to the parent. For any other value, raise a TypeError directing the caller to the DSA pool. The base class still validates unknown keywords.

- [`sglang_kunlun/hooks/mem_cache/kunlun_pools.py`](https://github.com/QIW9/sglang-kunlun/blob/0031e48cc00f9e773b3c3bea2a4d89d976d4f434/sglang_kunlun/hooks/mem_cache/kunlun_pools.py)
- [`test/test_kunlun_mla_init.py`](https://github.com/QIW9/sglang-kunlun/blob/0031e48cc00f9e773b3c3bea2a4d89d976d4f434/test/test_kunlun_mla_init.py)

### Test environment and commands

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

These commands assume a clean checkout with this fork as `origin` and a configured Kunlun runtime and plugin.

```bash
git fetch origin fix/kunlun-paged-kv-layout fix/kunlun-mla-pool-init
git switch --detach origin/fix/kunlun-mla-pool-init
pre-commit run --from-ref origin/fix/kunlun-paged-kv-layout --to-ref HEAD
pytest -q test/test_kunlun_mla_init.py
pytest -q test
```

### Validation results

On the P800 host, `pytest -q test` passed all 15 tests on this branch. In a separate PyTorch 2.9.0 CPU environment, 8 passed and 7 skipped for device or optional dependency requirements.

The targeted suite went from two failures and two passes to four passes. Both layers expose K and V buffers of `(384, 1, 576)` and `(384, 1, 512)`, including one reserved page. Index dimension 128 and an unknown keyword both raise the expected errors.

### Compatibility and limits

This change covers plain MLA pool construction. A reduced DeepSeek-V2-Lite-Chat configuration with three layers, 16 routed experts and dummy weights now initializes the pool. Warm-up still encounters an independent shape error in `k_rope.view`. Full model generation and DSA inference remain unverified.

---

## Checklist (Required)

- [x] All code changes pass the [`pre-commit`](https://github.com/baidu-baige/sglang-kunlun/blob/main/CONTRIBUTING.md) checks.
- [x] Commits are signed off using `git commit -s`.
- [x] The PR title is properly classified (see below).

---

## PR Type

- `[Bugfix]` – Bug fixes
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
