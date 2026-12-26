<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][Attention] Preserve full KV lengths for mixed batches and split prefill

## PR Description

[Related issue description and reproduction](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B20/issue.en.md) · [`9557b94`](https://github.com/QIW9/sglang-kunlun/commit/9557b94446119a8316a4442588ca0852ca18a91a) · [`fix/kunlun-shared-kv-prefill...fix/kunlun-mixed-batch-metadata`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-shared-kv-prefill...fix/kunlun-mixed-batch-metadata)

The diff starts at [`fix/kunlun-shared-kv-prefill`](https://github.com/QIW9/sglang-kunlun/tree/c57860f8c269e0ac640787774ab8c2248682e5b4). When submitting individually, land its prerequisites first.

<!-- FIX #xxxx -->
<!-- Replace the placeholder with the assigned issue number and remove the comment delimiters when submitting. -->

### Problem and impact

`MIXED` and `SPLIT_PREFILL` enter the prefill branch, but only `EXTEND` populated the cumulative lengths required by Kunlun. Missing KV offsets cause dispatch to use K/V from the current chunk. Cached requests can lose their history and diverge or repeat tokens while still returning HTTP 200.

Small timing changes affect batch membership. Use a fixed two-row operator test to isolate scheduling, then issue concurrent generation requests to check user-visible effects.

### Implementation

Build the same host and device offsets for mixed and split prefill as for ordinary prefill. Keep draft extend V2 on its speculative metadata path. Preserve the original local-attention initialization condition. Full KV lengths determine whether to read the page table.

- [`sglang_kunlun/hooks/layers/attention/kunlun_backend.py`](https://github.com/QIW9/sglang-kunlun/blob/9557b94446119a8316a4442588ca0852ca18a91a/sglang_kunlun/hooks/layers/attention/kunlun_backend.py)
- [`test/test_kunlun_mixed_prefill.py`](https://github.com/QIW9/sglang-kunlun/blob/9557b94446119a8316a4442588ca0852ca18a91a/test/test_kunlun_mixed_prefill.py)

### Test environment and commands

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

These commands assume a clean checkout with this fork as `origin` and a configured Kunlun runtime and plugin.

```bash
git fetch origin fix/kunlun-shared-kv-prefill fix/kunlun-mixed-batch-metadata
git switch --detach origin/fix/kunlun-mixed-batch-metadata
pre-commit run --from-ref origin/fix/kunlun-shared-kv-prefill --to-ref HEAD
pytest -q test/test_kunlun_mixed_prefill.py
pytest -q test
```

### Validation results

On the P800 host, `pytest -q test` passed all 19 tests on this branch. In a separate PyTorch 2.9.0 CPU environment, 1 passed and 18 skipped for device or optional dependency requirements.

- Four of six new tests failed before the fix. All six pass with the real P800 operator across three modes and both zero and full-page prefixes.
- With mixed scheduling enabled on two devices, 3/21 outputs originally matched the complete token IDs from the control. After the fix, 21/21 match. Another 44/44 sequential and concurrent generations agree with CPU.
- A separate run with Radix and the default chunk budget matched 21/21 controls and all 44 ordinary generation cases.

### Compatibility and limits

Live service coverage applies to mixed batches. Split prefill was tested at operator level. The concurrent counts apply to the listed inputs and scheduling settings. The additional Radix plus forced 256-token chunk comparison is recorded separately.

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
