# [Bugfix][Kernel][Attention] Use paged MHA buffers and offload logical token slots

## PR description

After Qwen3-0.6B loads, both ranks fail the first forward pass with `Tensor key_cache has wrong dim! Expected 4`. Equal-width K/V buffers have three dimensions while writes and paged reads require four. Flattening an existing unequal-width cache also mixes heads with page offsets, and allocator offload fails with a TypeError on `mamba_indices`.

Allocate both buffers in `[block, head, offset, dim]` order and round up a partial final page. Report physical page bytes and index logical slots by block and offset. Accept the allocator’s optional argument while keeping the layer-major chunk format.

[Bug report and reproduction](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B2/issue.en.md) · [`48eea54`](https://github.com/QIW9/sglang-kunlun/commit/48eea544d7a12d82e0cea78066994c4c489b9974) · [`main...fix/kunlun-paged-kv-layout`](https://github.com/QIW9/sglang-kunlun/compare/main...fix/kunlun-paged-kv-layout)

## Validation

- `pytest -q test/test_kunlun_paged_kv.py` passes four CPU layout cases plus two real operator tests on P800. Coverage includes two layers, noncontiguous slots across pages, CPU offload, reverse-order restore and the reserved page.
- With TP2, the explicit launcher, the default backend with graphs and page sizes 1 and 256 all reached readiness. Each run matched the CPU reference on all 44 complete output ID sequences.

## Scope

Covers the MHA/GQA pool and its offload API. Full HiCache and cross-process PD transport were not exercised. B7 separately addresses padding when K and V widths differ by a value other than 64.

## Checklist

- [x] Changed files pass `pre-commit`.
- [x] Commits include sign-offs from `git commit -s`.
- [x] The title identifies the fix and affected component.
