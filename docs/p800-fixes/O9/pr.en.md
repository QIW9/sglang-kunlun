<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Kernel][Attention] Reuse host sequence lengths to avoid a prefill readback

## PR Description

[Related issue description and reproduction](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/O9/issue.en.md) · [`c86d48c`](https://github.com/QIW9/sglang-kunlun/commit/c86d48c9b1e92f869e3fdc37dc0d5de3ca89d04e) · [`fix/kunlun-mixed-batch-metadata...perf/kunlun-prefill-lengths`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-mixed-batch-metadata...perf/kunlun-prefill-lengths)

The diff starts at [`fix/kunlun-mixed-batch-metadata`](https://github.com/QIW9/sglang-kunlun/tree/9557b94446119a8316a4442588ca0852ca18a91a). When submitting individually, land its prerequisites first.

Upstream [PR #34](https://github.com/baidu-baige/sglang-kunlun/pull/34) discusses length buffers for DeepSeek V4. This change reuses lengths within a batch in the general Kunlun attention backend.

<!-- FIX #xxxx -->
<!-- Replace the placeholder with the assigned issue number and remove the comment delimiters when submitting. -->

### Problem and impact

The scheduler already supplies CPU lengths. The general attention backend copies a host tensor into another tensor, builds query offsets twice and synchronously reads back KV offsets already computed on the host. This work repeats for each prefill chunk.

The measurement covers ordinary prefill init_forward_metadata, including device cumulative sums and page table preparation. Synchronize before and after each timed block without forcing a synchronization between calls.

### Implementation

Compute the host KV offsets once per batch for both consumers. Reuse the existing device cumulative sum. Build a separate host query vector only when query lengths differ from KV lengths. Remove duplicate work and the unreachable device fallback. Preserve dedicated speculative metadata.

- [`sglang_kunlun/hooks/layers/attention/kunlun_backend.py`](https://github.com/QIW9/sglang-kunlun/blob/c86d48c9b1e92f869e3fdc37dc0d5de3ca89d04e/sglang_kunlun/hooks/layers/attention/kunlun_backend.py)
- [`test/test_kunlun_mixed_prefill.py`](https://github.com/QIW9/sglang-kunlun/blob/c86d48c9b1e92f869e3fdc37dc0d5de3ca89d04e/test/test_kunlun_mixed_prefill.py)

### Test environment and commands

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

These commands assume a clean checkout with this fork as `origin` and a configured Kunlun runtime and plugin.

```bash
git fetch origin fix/kunlun-mixed-batch-metadata perf/kunlun-prefill-lengths
git switch --detach origin/perf/kunlun-prefill-lengths
pre-commit run --from-ref origin/fix/kunlun-mixed-batch-metadata --to-ref HEAD
pytest -q test/test_kunlun_mixed_prefill.py
pytest -q test
```

### Validation results

On the P800 host, `pytest -q test` passed all 19 tests on this branch. In a separate PyTorch 2.9.0 CPU environment, 1 passed and 18 skipped for device or optional dependency requirements.

- Six strengthened cases reject `Tensor.cpu()` on the ordinary path, check reuse, host placement and INT32 types, then exercise real attention outputs. All six observed a readback originally and now pass.
- Across eight shapes, ABBA measurements show 26.4% to 32.2% less time in metadata preparation.
- Two-device mixed, mixed with Radix and overlap runs each matched 44/44 regular generations. The small pool matched the large control on 36/36. With Radix, 256-token chunks and mixed scheduling, both before/after comparisons matched 21/21.

| Batch | Prefix | Before (µs) | After (µs) | Reduction |
| --- | --- | --- | --- | --- |
| 1 | 0 | 223.51 | 153.94 | 31.1% |
| 1 | 1024 | 261.74 | 189.57 | 27.6% |
| 8 | 0 | 238.79 | 167.38 | 29.9% |
| 8 | 1024 | 278.70 | 205.02 | 26.4% |
| 32 | 0 | 240.81 | 168.03 | 30.2% |
| 32 | 1024 | 281.19 | 206.69 | 26.5% |
| 128 | 0 | 250.04 | 169.41 | 32.2% |
| 128 | 1024 | 296.72 | 213.30 | 28.1% |

### Compatibility and limits

Timing covers metadata preparation only. With Radix and 256-token chunks, toggling mixed scheduling changed 1/21 continuations on both revisions. At the first difference, token 46, the CPU FP32 top two logits on the identical prefix were about 0.00667 apart and tied in CPU FP16. The data establish neither end-to-end throughput gains nor equivalence across all scheduling modes.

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
