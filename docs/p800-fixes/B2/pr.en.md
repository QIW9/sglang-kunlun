<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][Attention] Use paged MHA buffers and offload logical token slots

## PR Description

[Related issue description and reproduction](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B2/issue.en.md) · [`48eea54`](https://github.com/QIW9/sglang-kunlun/commit/48eea544d7a12d82e0cea78066994c4c489b9974) · [`main...fix/kunlun-paged-kv-layout`](https://github.com/QIW9/sglang-kunlun/compare/main...fix/kunlun-paged-kv-layout)

Related to defect 2 of upstream [issue #36](https://github.com/baidu-baige/sglang-kunlun/issues/36). Scope is limited to the layout and offload issues below.

<!-- FIX #xxxx -->
<!-- Replace the placeholder with the assigned issue number and remove the comment delimiters when submitting. -->

### Problem and impact

On the original `main` revision, we tested two Kunlun P800 devices with TP2 and FP16. Both Qwen3-0.6B and Qwen3-4B load their weights successfully but fail on the first KV cache write before the server becomes ready. For Qwen3-4B, the failure occurs during decode graph capture in `forward_decode` → `set_kv_buffer` → `reshape_and_cache`.

```text
RuntimeError: Tensor key_cache has wrong dim! Expected 4
```

The pool allocates 3D buffers for equal-width K/V, while the write kernel and paged reads require 4D buffers. Flattening the existing 4D buffers for unequal-width K/V mixes heads with page offsets and can access the wrong slots during CPU offload and restore. The original methods also raise a `TypeError` when the allocator passes the optional `mamba_indices` keyword.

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
- Qwen3-0.6B reached readiness in four TP2 configurations. We tested the explicit Kunlun backend with graphs disabled, the default backend with graphs enabled, page size 1 and page size 256. Each matched the CPU reference on all 44 complete output token ID sequences, **176/176** in total.

**Qwen3-4B on two P800 devices**

Qwen3-4B has 36 layers, 32 attention heads, 8 KV heads and a head dimension of 128. TP2 places 4 KV heads on each device. With a capacity of 32,768 tokens and 128 tokens per page, each layer’s K and V buffers change from `[32896, 4, 128]` to `[257, 4, 128, 128]`. The new shape includes reserved block 0 and preserves the element count.

Once the server was ready, we ran the same 22 inputs sequentially and again with up to 8 concurrent requests. Inputs ranged from 4 to 1,536 tokens, with `temperature=0` and `max_new_tokens=16`. Each match requires the complete output token ID sequence, including EOS, to equal the CPU reference.

| Revision | Prefill chunk (tokens) | Server status | Sequential matches | Concurrent matches | Total |
| --- | ---: | --- | ---: | ---: | ---: |
| `main` [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) | 8192 | First KV write failed | Not run | Not run | — |
| B2 only [`48eea54`](https://github.com/QIW9/sglang-kunlun/commit/48eea544d7a12d82e0cea78066994c4c489b9974) | 8192 | Ready | 22/22 | 22/22 | **44/44** |
| B2 only [`48eea54`](https://github.com/QIW9/sglang-kunlun/commit/48eea544d7a12d82e0cea78066994c4c489b9974) | 256 | Ready | 22/22 | 19/22 | **41/44** |
| B2 + B3 [`fa50a16`](https://github.com/QIW9/sglang-kunlun/commit/fa50a161c5669df74a1fef3103593e601cb6eec9) | 256 | Ready | 22/22 | 22/22 | **44/44** |

With B2, warmup completed at both chunk sizes. With 256-token chunks, the concurrent requests with 511, 512 and 513 input tokens all returned HTTP 200 but produced only EOS (`[151645]`). The reference was “Paris” followed by EOS (`[59604, 151645]`). The last row adds only the separate [B3 prefill causality fix](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B3/pr.en.md) as a control. B3 is outside the scope of this PR.

**Reproducing the Qwen3-4B runs**

Set `MODEL` to a local Qwen3-4B checkpoint and run the plugin launcher from the checkout for each revision. The default chunk size is 8192. Set `CHUNK=256` and restart to test smaller chunks. Decode graphs stay enabled with the Radix cache and overlap scheduling disabled.

```bash
source setup_env.sh
export XPU_VISIBLE_DEVICES=0,1 CUDA_VISIBLE_DEVICES=0,1
unset SGLANG_PLATFORM SGLANG_USE_XPU
python -m sglang_kunlun.launch \
  --model-path "$MODEL" --host 127.0.0.1 --port 31129 \
  --tp-size 2 --dtype float16 --attention-backend kunlun \
  --context-length 4096 --max-total-tokens 32768 --max-running-requests 16 \
  --mem-fraction-static 0.35 --random-seed 42 --cuda-graph-max-bs-decode 16 \
  --disable-overlap-schedule --disable-radix-cache \
  --chunked-prefill-size "${CHUNK:-8192}"
```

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
