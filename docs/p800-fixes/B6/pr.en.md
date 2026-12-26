# [Bugfix][Kernel][Attention] Allocate decode pages for the rows crossing a boundary

## PR description

Six of nine decode rows need a new page. The allocator treats the kernel’s padded read width of 16 as the minimum free capacity. Both ranks report `Decode out of memory` and the connection closes with 1,920 tokens, or 15 pages of 128 tokens, still available.

Compute demand from the host lengths and merge released pages if necessary. Keep the kernel when the free list covers the padded read width. Otherwise, assign page starts to crossing rows in batch order and return int64 slots.

[Bug report and reproduction](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B6/issue.en.md) · [`363f42c`](https://github.com/QIW9/sglang-kunlun/commit/363f42cb4ced26c360ee8abc10a733d0d71cfbd2) · [`main...fix/kunlun-decode-page-tail`](https://github.com/QIW9/sglang-kunlun/compare/main...fix/kunlun-decode-page-tail)

## Validation

- All six cases in `pytest -q test/test_kunlun_decode_allocator.py` pass, including true exhaustion, zero demand, released pages and forced Torch execution.
- Checked 2,530 allocation and release combinations on P800 across page sizes 16, 32, 64, 128 and 256.
- Qwen3-0.6B TP2 matched the larger pool on full output IDs for 36/36 boundary and 222/222 pressure requests. Churn matched the CPU reference on 380/380 requests and the regular suite on 44/44.

## Scope

Preserves kernel padding requirements and the return value on true exhaustion. The change is confined to decode allocation.

## Checklist

- [x] Changed files pass `pre-commit`.
- [x] Commits include sign-offs from `git commit -s`.
- [x] The title identifies the fix and affected component.
