<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][Attention] Report token and page bytes for 16-bit DeepSeek V4 KV

## PR Description

[Related issue description and reproduction](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B8/issue.en.md) · [`56943bc`](https://github.com/QIW9/sglang-kunlun/commit/56943bcb3e1d15ebf66b20dc7aa83e22979b700d) · [`main...fix/kunlun-dsv4-kv-byte-counts`](https://github.com/QIW9/sglang-kunlun/compare/main...fix/kunlun-dsv4-kv-byte-counts)

Related to upstream [issue #54](https://github.com/baidu-baige/sglang-kunlun/issues/54) and [PR #55](https://github.com/baidu-baige/sglang-kunlun/pull/55). This change checks both token and page bytes on main.

<!-- FIX #xxxx -->
<!-- Replace the placeholder with the assigned issue number and remove the comment delimiters when submitting. -->

### Problem and impact

With FP16 or BF16 storage, `get_bytes_per_token()` returns 512 and `bytes_per_page_padded` returns 65,536. The device tensor measures 1,024 and 131,072 bytes respectively. Each row of a byte-addressed host mirror built from that metadata can hold only half a page.

The page contains 65,536 half-precision elements. A uint8 host mirror must reserve 131,072 bytes per row.

### Implementation

Define 448 + 64 as the element count per token. Allocate the aligned buffer in elements and multiply by the storage dtype’s `itemsize` when reporting bytes. Delegate other packed formats to their original implementation to preserve scale and alignment rules.

- [`sglang_kunlun/hooks/mem_cache/deepseek_v4_memory_pool.py`](https://github.com/QIW9/sglang-kunlun/blob/56943bcb3e1d15ebf66b20dc7aa83e22979b700d/sglang_kunlun/hooks/mem_cache/deepseek_v4_memory_pool.py)
- [`test/test_kunlun_dsv4_page_bytes.py`](https://github.com/QIW9/sglang-kunlun/blob/56943bcb3e1d15ebf66b20dc7aa83e22979b700d/test/test_kunlun_dsv4_page_bytes.py)

### Test environment and commands

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

These commands assume a clean checkout with this fork as `origin` and a configured Kunlun runtime and plugin.

```bash
git fetch origin main fix/kunlun-dsv4-kv-byte-counts
git switch --detach origin/fix/kunlun-dsv4-kv-byte-counts
pre-commit run --from-ref origin/main --to-ref HEAD
pytest -q test/test_kunlun_dsv4_page_bytes.py
pytest -q test
```

### Validation results

On the P800 host, `pytest -q test` passed all 16 tests on this branch. In a separate PyTorch 2.9.0 CPU environment, 10 passed and 6 skipped for device or optional dependency requirements.

- The 11 new cases went from ten failures and one pass to all passing. CPU coverage includes FP16 and BF16 at page sizes 1, 64, 128 and 256, plus delegation for packed storage.
- Constructed two-layer device pools and actual host mirrors on P800 for both half types. Every device buffer remained 2 MiB aligned. Copying a full page as bytes and viewing it in the original dtype preserved every element.

### Compatibility and limits

Only the units for half-precision storage change. Device tensor sizes are unchanged. Host mirror construction and full-page copies were exercised. Full DeepSeek V4 serving, TP8 and the complete HiCache pipeline were outside this run.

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
