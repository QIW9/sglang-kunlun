<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Attention][Kernel] Use local layer indices for Kunlun MLA writes to avoid corrupting adjacent layers

## PR Description

[Related issue description and reproduction](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B28/issue.en.md) · [`d50d075`](https://github.com/QIW9/sglang-kunlun/commit/d50d0753f9282c536436d4c6db15c8bbb29db1e0) · [`fix/kunlun-mla-pool-init...fix/kunlun-mla-local-layer`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-mla-pool-init...fix/kunlun-mla-local-layer)

The diff starts at [`fix/kunlun-mla-pool-init`](https://github.com/QIW9/sglang-kunlun/tree/0031e48cc00f9e773b3c3bea2a4d89d976d4f434). When submitting individually, land its prerequisites first.

<!-- FIX #xxxx -->
<!-- Replace the placeholder with the assigned issue number and remove the comment delimiters when submitting. -->

### Problem and impact

Each pipeline stage allocates an MLA cache for its local layers. SGLang subtracts start_layer on reads, but the Kunlun writer indexes the local list with a global layer ID. In a pool serving global layers 1 and 2, writing layer 1 silently sends the buffer for layer 2 to the kernel. Writing layer 2 raises `IndexError: list index out of range`.

Slot indices refer to tokens. Valid token positions can still leave stale data for a later read if the write selects the wrong layer.

### Implementation

Select `layer_id - self.start_layer` in the local list before calling `set_mla_kv_buffer_triton`. This matches the mapping used by the inherited get_key_buffer method. Dtype conversion, input flattening and slot order are unchanged.

- [`sglang_kunlun/hooks/mem_cache/kunlun_pools.py`](https://github.com/QIW9/sglang-kunlun/blob/d50d0753f9282c536436d4c6db15c8bbb29db1e0/sglang_kunlun/hooks/mem_cache/kunlun_pools.py)
- [`test/test_kunlun_mla_init.py`](https://github.com/QIW9/sglang-kunlun/blob/d50d0753f9282c536436d4c6db15c8bbb29db1e0/test/test_kunlun_mla_init.py)

### Test environment and commands

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

These commands assume a clean checkout with this fork as `origin` and a configured Kunlun runtime and plugin.

```bash
git fetch origin fix/kunlun-mla-pool-init fix/kunlun-mla-local-layer
git switch --detach origin/fix/kunlun-mla-local-layer
pre-commit run --from-ref origin/fix/kunlun-mla-pool-init --to-ref HEAD
pytest -q test/test_kunlun_mla_init.py
pytest -q test
```

### Validation results

On the P800 host, `pytest -q test` passed all 22 tests on this branch. In a separate PyTorch 2.9.0 CPU environment, 11 passed and 11 skipped for device or optional dependency requirements.

The seven new cases went from six failures and one pass to seven passes. Three cases use a recording kernel to check buffer identity. Four P800 cases write the first and last layers in BF16 and FP16, then compare every element of both (384, 1, 576) buffers. Before the fix, 1710 expected elements in the first layer were missing in each dtype, and the last layer raised IndexError in both.

### Compatibility and limits

Tests construct a nonzero-start pool in one process. Multi-node pipeline execution and full DeepSeek generation remain untested. The change concerns the plain MLA write destination only. It leaves DSA indexing, attention warm-up and interprocess transfers untouched.

---

## Checklist (Required)

- [x] All code changes pass the [`pre-commit`](https://github.com/baidu-baige/sglang-kunlun/blob/main/CONTRIBUTING.md) checks.
- [x] Commits are signed off using `git commit -s`.
- [x] The PR title is properly classified (see below).

---

## PR Type

- `[Bugfix]` – Bug fixes
- `[Attention]` – Attention backends and KV-cache access
- `[Kernel]` – Kernel shims and operator implementations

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
