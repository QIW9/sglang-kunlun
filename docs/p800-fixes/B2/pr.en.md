<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][Attention] Use paged MHA buffers and offload logical token slots

## PR Description

[Related issue description and reproduction](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B2/issue.en.md) · [`48eea54`](https://github.com/QIW9/sglang-kunlun/commit/48eea544d7a12d82e0cea78066994c4c489b9974) · [`main...fix/kunlun-paged-kv-layout`](https://github.com/QIW9/sglang-kunlun/compare/main...fix/kunlun-paged-kv-layout)

Related to defect 2 of upstream [issue #36](https://github.com/baidu-baige/sglang-kunlun/issues/36). Scope is limited to the layout and offload issues below.

<!-- FIX #xxxx -->
<!-- Replace the placeholder with the assigned issue number and remove the comment delimiters when submitting. -->

### Problem and impact

After Qwen3-0.6B loads, both ranks fail the first forward pass with `Tensor key_cache has wrong dim! Expected 4`. Equal-width K/V buffers have three dimensions while writes and paged reads require four. Flattening an existing unequal-width cache also mixes heads with page offsets, and allocator offload fails with a TypeError on `mamba_indices`.

The allocator passes a keyword to the MHA offload method. A layout fix must also preserve this interface and the mapping for noncontiguous slots.

### Implementation

Allocate both buffers in `[block, head, offset, dim]` order and round up a partial final page. Report physical page bytes and index logical slots by block and offset. Accept the allocator’s optional argument while keeping the layer-major chunk format.

- [`sglang_kunlun/hooks/mem_cache/kunlun_pools.py`](https://github.com/QIW9/sglang-kunlun/blob/48eea544d7a12d82e0cea78066994c4c489b9974/sglang_kunlun/hooks/mem_cache/kunlun_pools.py)
- [`test/test_kunlun_paged_kv.py`](https://github.com/QIW9/sglang-kunlun/blob/48eea544d7a12d82e0cea78066994c4c489b9974/test/test_kunlun_paged_kv.py)

### Test environment and commands

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

These commands assume a clean checkout with this fork as `origin` and a configured Kunlun runtime and plugin.

```bash
git fetch origin main fix/kunlun-paged-kv-layout
git switch --detach origin/fix/kunlun-paged-kv-layout
pre-commit run --from-ref origin/main --to-ref HEAD
pytest -q test/test_kunlun_paged_kv.py
pytest -q test
```

### Validation results

The full branch suite was run independently on each Kunlun P800 device with one device visible per process. Both card 0 and card 1 reported **11/11 passed, 0 failed and 0 skipped**.

In a separate PyTorch 2.9.0 CPU environment, the baseline CI dependency set reported 5 passed and 6 skipped. After adding the available software-only dependencies, the result was 7 passed and 4 skipped. The remaining skipped cases require the Kunlun runtime and device operators, so a CPU-only environment cannot replace the hardware run. The P800 runs are the complete acceptance test for this change.

- `pytest -q test/test_kunlun_paged_kv.py` passed four CPU layout cases and two real operator cases on each P800. Coverage includes two layers, noncontiguous slots across pages, CPU offload, reverse-order restore and the reserved page.
- With TP2, the explicit launcher, the default backend with graphs and page sizes 1 and 256 all reached readiness. Each run matched the CPU reference on all 44 complete output ID sequences.
- The card 0 and card 1 full-suite logs both record `11 passed`. No device test was hidden by a skip marker.

### Compatibility and limits

Covers the MHA/GQA pool and its offload API. Full HiCache and cross-process PD transport were not exercised. B7 separately addresses padding when K and V widths differ by a value other than 64.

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
