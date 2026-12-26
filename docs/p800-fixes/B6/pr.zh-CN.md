# [Bugfix][Kernel][Attention] 按实际跨页行数分配解码页

## 变更说明

9 条请求同时解码，6 条需要新页。分配器把内核补齐到 16 行的读取需求当作最低可用容量，两卡均报 `Decode out of memory`，连接断开。此时日志仍显示 1920 个可用 token，按每页 128 个 token 计算还有 15 页。

先按 CPU 端序列长度计算所需页数，必要时合并已释放的页。空闲页足以覆盖补齐宽度时仍走原算子。尾部不足补齐宽度时，按批次顺序将新页首地址写到跨页行，返回 int64 槽号。

[问题与复现步骤](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B6/issue.zh-CN.md) · [`363f42c`](https://github.com/QIW9/sglang-kunlun/commit/363f42cb4ced26c360ee8abc10a733d0d71cfbd2) · [`main...fix/kunlun-decode-page-tail`](https://github.com/QIW9/sglang-kunlun/compare/main...fix/kunlun-decode-page-tail)

## 验证结果

- `pytest -q test/test_kunlun_decode_allocator.py` 的 6 个用例通过，涵盖确实不足、无需新页、已释放页和强制 Torch 路径。
- P800 上对照 2530 组分配和释放，页大小覆盖 16、32、64、128、256。
- Qwen3-0.6B TP2 小池与大池的输出 ID 逐个一致，跨页请求 36/36，压力请求 222/222。交替负载 380/380、常规请求 44/44 与 CPU 参考一致。

## 适用范围

保留原内核的补齐约束和真实耗尽时的返回值。该修改只涉及解码分配。

## 提交检查

- [x] 修改文件已通过 `pre-commit` 检查。
- [x] 提交已使用 `git commit -s` 签署。
- [x] 标题包含修复类型和模块标签。
