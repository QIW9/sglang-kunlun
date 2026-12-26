# [Bugfix][Kernel][Attention] 统一 Kunlun MHA 分页缓存布局并按槽位卸载

## 变更说明

Qwen3-0.6B 双卡加载完成后，两端在第一次 forward 时报 `Tensor key_cache has wrong dim! Expected 4`。等维 K/V 被分配为三维，而写入和分页读取要求四维。现有异维缓存按 token 展平后还会混淆头和页内偏移，分配器传入 `mamba_indices` 时卸载直接抛出 TypeError。

统一分配 `[页, 头, 页内偏移, 维度]` 的张量，向上取整保留不足一页的尾部。按物理页报告字节数，用页号和偏移定位逻辑槽。接收分配器传入的可选参数，保留原有的分层分块格式。

[问题与复现步骤](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B2/issue.zh-CN.md) · [`48eea54`](https://github.com/QIW9/sglang-kunlun/commit/48eea544d7a12d82e0cea78066994c4c489b9974) · [`main...fix/kunlun-paged-kv-layout`](https://github.com/QIW9/sglang-kunlun/compare/main...fix/kunlun-paged-kv-layout)

## 验证结果

- `pytest -q test/test_kunlun_paged_kv.py` 在 CPU 上通过 4 个布局用例，在 P800 上另通过 2 个真实算子用例。覆盖两层、非连续槽位、跨页、CPU 卸载、倒序回填和保留页。
- TP2 显式入口、默认后端启用图、页大小 1 和 256 四组均就绪，每组 44/44 个输出与 CPU 参考的完整 token ID 一致。

## 适用范围

仅覆盖 MHA/GQA 缓存及其卸载接口。未运行完整 HiCache 或跨进程 PD 传输。K/V 宽度差不等于 64 的填充问题由 B7 单独处理。

## 提交检查

- [x] 修改文件已通过 `pre-commit` 检查。
- [x] 提交已使用 `git commit -s` 签署。
- [x] 标题包含修复类型和模块标签。
