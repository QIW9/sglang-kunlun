<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Kernel][Attention] Fix paged KV cache layout and CPU offload for Kunlun MHA

## PR Description

[Related issue description and reproduction](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B2/issue.en.md) · [`48eea54`](https://github.com/QIW9/sglang-kunlun/commit/48eea544d7a12d82e0cea78066994c4c489b9974) · [`main...fix/kunlun-paged-kv-layout`](https://github.com/QIW9/sglang-kunlun/compare/main...fix/kunlun-paged-kv-layout)

Related to [#36](https://github.com/baidu-baige/sglang-kunlun/issues/36), defect 2. The issue was reported on `v0.5.17-dev`. This change was developed and tested against `main` at [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e).

<!-- FIX #xxxx -->
<!-- Replace the placeholder with the assigned issue number and remove the comment delimiters when submitting. -->

### 1. Problem and impact

We ran **Qwen3-32B** on two Kunlun P800 devices with TP2 and FP16. On `main`, both ranks load the weights and allocate the KV cache. The first KV write during warmup fails before the server becomes ready. With decode graphs disabled, the failing call path is `forward_extend` → `set_kv_buffer` → `reshape_and_cache`.

```text
RuntimeError: Tensor key_cache has wrong dim! Expected 4
```

**The cache layout depends on the K/V head dimensions.** `KunlunMHATokenToKVPool._create_buffers()` allocates 3D buffers when the head dimensions match. The `reshape_and_cache` kernel requires a 4D paged cache for both cases.

| Condition | Original buffer shape | Dimensions |
| --- | --- | --- |
| `head_dim == v_head_dim` | `[num_tokens, num_heads, head_dim]` | 3 |
| `head_dim != v_head_dim` | `[num_blocks, num_heads, page_size, head_dim]` | 4 |

**CPU offload and restore can access the wrong slots.** The original pool uses a 4D layout for unequal K/V widths. In this layout, the page-offset dimension separates successive heads of the same token. Flattening the buffer into token rows mixes head indices with offsets within a page. This can corrupt the mapping for noncontiguous slots across page boundaries.

**The pool rejects an allocator keyword.** The paged allocator passes an optional `mamba_indices` argument. The original offload and restore methods reject the keyword with a `TypeError`.

### 2. Implementation

Allocate both K and V as 4D paged buffers. Reserve block 0 for padding and round up the last partial page.

```python
num_blocks = (self.size + self.page_size - 1) // self.page_size + 1
shape = (num_blocks, self.head_num, self.page_size, self.head_dim)
```

Map each logical slot to its physical block and offset. Gather or restore all heads for each token in the requested slot order.

```python
block_idx = slots // self.page_size
block_offset = slots % self.page_size
indices = (block_idx, slice(None), block_offset)
```

- Update K/V pointers, byte strides and contiguous buffer metadata to report the size of a full physical page per item.
- Accept the optional `mamba_indices` argument in `get_cpu_copy` and `load_cpu_copy` while preserving the existing layer-major chunk format.

### 3. Files changed

| File | Changes |
| --- | --- |
| [`sglang_kunlun/hooks/mem_cache/kunlun_pools.py`](https://github.com/QIW9/sglang-kunlun/blob/48eea544d7a12d82e0cea78066994c4c489b9974/sglang_kunlun/hooks/mem_cache/kunlun_pools.py) | Paged buffer allocation, memory metadata, CPU offload and restore |
| [`test/test_kunlun_paged_kv.py`](https://github.com/QIW9/sglang-kunlun/blob/48eea544d7a12d82e0cea78066994c4c489b9974/test/test_kunlun_paged_kv.py) | Regression tests for layout, cross-page access and device operators |

### 4. Test environment

| Component | Version or configuration |
| --- | --- |
| OS | TencentOS Server 3.2 |
| Hardware | Kunlun P800 OAM × 2 |
| Driver | 5.0.21.43 |
| XCCL | 3.1.8.1 |
| Python | 3.10.22 |
| SGLang | 0.5.14 |
| PyTorch | 2.9.0+cu128 (torch_xmlir) |
| kunlun_ops | 0.1.204 |
| xspeedgate_ops | 1.4.0 |
| Model | [Qwen/Qwen3-32B](https://www.modelscope.cn/models/Qwen/Qwen3-32B) · `71e9ba7` |
| Tensor parallelism | TP2 |
| Dtype | FP16 |

### 5. Qwen3-32B validation on two P800 devices

Qwen3-32B uses grouped-query attention with 64 layers, 64 query heads, 8 KV heads and a head dimension of 128 for both K and V. TP2 places 4 KV heads on each device. Both runs used the full checkpoint, a KV capacity of 16,384 tokens, 128 tokens per page, an 8,192-token prefill chunk and an 8,192-token context.

| Revision | K or V shape per layer per rank | Warmup | Generation |
| --- | --- | --- | --- |
| `main` [`6b45561`](https://github.com/QIW9/sglang-kunlun/commit/6b45561853e4d140640b159d0393c95716668d1e) | `[16512, 4, 128]` | Write failed because the kernel requires a 4D cache | Not run |
| This fix alone [`48eea54`](https://github.com/QIW9/sglang-kunlun/commit/48eea544d7a12d82e0cea78066994c4c489b9974) | `[129, 4, 128, 128]` | Passed, server ready | **3/3** inputs generated 8 tokens each |

The 129 blocks include 128 usable pages and reserved block 0. Each K and V buffer retains its original element count. Once the server was ready, we sent a single batch to `/generate` with inputs of 5, 17 and 197 tokens. The longest input spans two pages. The request returned HTTP 200 and all three outputs finished with `length`. We checked output lengths without comparing token IDs against a CPU reference.

#### CPU offload and restore

The baseline server exits during warmup, so we tested a separate 64-layer pool matching one Qwen3-32B TP2 rank on each card independently. We supplied deterministic synthetic K/V values to the Kunlun kernel and exercised SGLang’s `Req.offload_kv_cache` and `Req.load_kv_cache` methods.

| Check | Baseline on both cards | With the fix on both cards |
| --- | --- | --- |
| Cross-page write | Cache dimension error | Passed |
| CPU offload | `get_cpu_copy` rejected `mamba_indices` | All selected K/V values matched |
| Reverse-order restore | `load_cpu_copy` rejected `mamba_indices` | All selected K/V values matched and block 0 stayed zero |

After offload failed on the baseline, we supplied a synthetic CPU copy to test restore independently. With the fix, we copied slots `128, 255, 256, 398, 511, 8301, 16511` in chunks of two rows, verified the CPU copy, cleared the device buffers and restored into the slots in reverse order. Across both cards we verified **917,504 FP16 elements** in each direction.

#### Reproduction

Set `MODEL` to the local Qwen3-32B checkpoint directory. Use a Python environment configured for Kunlun and set `PYTHON` to the interpreter path if needed. Run the same command from the repository root at `6b45561` and `48eea54`, making sure the plugin loads from the current checkout.

```bash
source setup_env.sh
export XPU_VISIBLE_DEVICES=0,1 CUDA_VISIBLE_DEVICES=0,1
export XMLIR_ENABLE_FAST_FC=0 XMLIR_LINEAR_CACHE_PARAM=0
unset SGLANG_PLATFORM SGLANG_USE_XPU
"${PYTHON:-python}" -m sglang_kunlun.launch \
  --model-path "$MODEL" --served-model-name Qwen3-32B \
  --host 127.0.0.1 --port 31238 --tp-size 2 --dtype float16 \
  --attention-backend kunlun --reasoning-parser qwen3 \
  --context-length 8192 --max-total-tokens 16384 --page-size 128 \
  --chunked-prefill-size 8192 --max-running-requests 8 \
  --mem-fraction-static 0.88 --random-seed 42 \
  --disable-cuda-graph --cuda-graph-max-bs-decode 8 \
  --disable-radix-cache --disable-overlap-schedule \
  --model-loader-extra-config '{"num_threads":4}'
```

The baseline raises the dimension error during warmup. Once the fixed server is ready, run the following Python script in a second terminal to verify generation.

```python
import requests

response = requests.post(
    "http://127.0.0.1:31238/generate",
    json={
        "text": [
            "The capital of France is",
            "1, 2, 3, 4, 5, 6,",
            "Hello! " * 95 + "What is 1+1?",
        ],
        "sampling_params": {"temperature": 0, "max_new_tokens": 8, "ignore_eos": True},
    },
    timeout=90,
)
response.raise_for_status()
meta = [item["meta_info"] for item in response.json()]
assert [item["prompt_tokens"] for item in meta] == [5, 17, 197]
assert all(item["completion_tokens"] == 8 for item in meta)
assert all(item["finish_reason"]["type"] == "length" for item in meta)
print("Qwen3-32B: 3/3")
```

#### Branch regression tests

These commands assume a clean checkout with the fork as `origin`, a configured Kunlun runtime and the plugin loaded from the checkout.

```bash
git fetch origin main fix/kunlun-paged-kv-layout
git switch --detach origin/fix/kunlun-paged-kv-layout
pre-commit run --from-ref origin/main --to-ref HEAD
"${PYTHON:-python}" -m pytest -q test/test_kunlun_paged_kv.py
"${PYTHON:-python}" -m pytest -q test
```

| Check | Result |
| --- | --- |
| New CPU layout and round-trip tests | 4/4 passed |
| New P800 device operator tests | 2/2 passed on each card |
| Full branch suite on P800 card 0 | **11/11 passed, 0 failed, 0 skipped** |
| Full branch suite on P800 card 1 | **11/11 passed, 0 failed, 0 skipped** |
| Separate CPU environment with baseline dependencies | 5 passed, 6 skipped |
| Separate CPU environment with software dependencies added | 7 passed, 4 skipped |
| pre-commit | Passed |

Cards 0 and 1 ran the complete suite independently with one visible device per process. The device tests cover two layers, four KV heads, seven noncontiguous slots across page boundaries and K/V head dimensions of 128/128 and 128/64. After offloading to CPU, the tests clear the device buffers and restore the data to slots in reverse order. They check each head and verify that block 0 remains untouched. A CPU-only environment cannot replace tests that require the Kunlun runtime and real device operators.

### 6. Compatibility and scope

This change covers the Kunlun MHA/GQA cache pool and its CPU offload API. The MLA and DeepSeek V4 cache implementations are unchanged. The `KVWriteLoc` and graph capture defects in #36 remain separate. Full HiCache workflows and cross-process prefill/decode transfers were not tested. Padding logic for other K/V width differences is unchanged.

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
