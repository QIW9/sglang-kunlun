<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Platform] 在健康检查退出前完成异步任务清理

## PR Description · 变更说明

[对应的 Issue 描述与复现步骤](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B16/issue.zh-CN.md) · [`fde402c`](https://github.com/QIW9/sglang-kunlun/commit/fde402c0c98e9e4c9f62347659866898adc31f6b) · [`main...fix/kunlun-health-probe-cleanup`](https://github.com/QIW9/sglang-kunlun/compare/main...fix/kunlun-health-probe-cleanup)

<!-- FIX #xxxx -->
<!-- 提交到目标仓库时，请用已分配的正式 Issue 编号替换上方占位并移除注释。 -->

### Problem and impact · 问题与影响

生成式健康检查会启动一个子任务。请求在等待期间被取消时，原有退出路径可能没有取消子任务或删除对应请求记录。心跳成功和超时路径中，即使已经发起取消，处理函数也会在生成器的异步清理完成前返回。

复现时保留一个无关请求，在生成器的 finally 中异步让出一次执行权，以区分发起取消和完成清理。

### Implementation · 修复方案

用 `try/finally` 覆盖等候和返回路径，取消本次生成任务并等待 `asyncio.gather(..., return_exceptions=True)`。在内层 finally 中按本次 rid 清理状态。保留原有的每秒心跳检查、超时和快速返回逻辑。

- [`sglang_kunlun/hooks/entrypoints/http_server.py`](https://github.com/QIW9/sglang-kunlun/blob/fde402c0c98e9e4c9f62347659866898adc31f6b/sglang_kunlun/hooks/entrypoints/http_server.py)
- [`test/test_kunlun_health_probe.py`](https://github.com/QIW9/sglang-kunlun/blob/fde402c0c98e9e4c9f62347659866898adc31f6b/test/test_kunlun_health_probe.py)

### Test environment and commands · 测试环境与命令

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

以下命令假设 `origin` 指向该 fork，已配置昆仑运行时和插件，工作区干净。

```bash
git fetch origin main fix/kunlun-health-probe-cleanup
git switch --detach origin/fix/kunlun-health-probe-cleanup
pre-commit run --from-ref origin/main --to-ref HEAD
pytest -q test/test_kunlun_health_probe.py
pytest -q test
```

### Validation results · 验证结果

该分支在 P800 环境运行 `pytest -q test`，12 项通过。独立的 PyTorch 2.9.0 CPU 环境中，8 项通过，4 项因设备或可选依赖要求跳过。

- 新增 7 项，原实现 3 项失败。修复后取消、心跳、超时、生成异常、服务启动、优雅退出和快速存活检查均通过。
- 与 B4 合并后复测单 worker、双 worker 两种部署，每组 44 条生成均匹配。两个 worker 的 6 条路由均返回 200，摘流期间就绪探针返回 507，恢复后返回 200。

### Compatibility and limits · 兼容性与验证边界

不改变普通生成请求和探针超时设置。任务取消由确定性异步测试覆盖，服务验证覆盖正常与摘流路径。缩短探针等待另见 O7。

---

## Checklist (Required) · 必填检查清单

- [x] 所有变更文件已通过 [`pre-commit`](https://github.com/baidu-baige/sglang-kunlun/blob/main/CONTRIBUTING.md) 检查。
- [x] 使用 `git commit -s` 签署提交。
- [x] PR 标题已使用下列分类前缀。

---

## PR Type · 变更类型

- `[Bugfix]` – 缺陷修复
- `[Platform]` – 平台启动及集成

---

<details>
<summary><b>Detailed Checklist (Click to Expand) · 详细检查清单</b></summary>

<h3>1. 代码质量</h3>

<ul>
    <li>通过 <code>pre-commit</code> 检查，包括静态检查和格式化。</li>
    <li>关键行为有注释，变更范围和兼容性说明可供维护者核对。</li>
    <li>检查代码结构、可读性和可维护性。</li>
</ul>

<h3>2. 测试</h3>

<ul>
    <li>新增或更新相关单元测试。</li>
    <li>按适用范围运行集成测试，未覆盖的场景列在上文。</li>
    <li>检查已有测试仍通过。</li>
</ul>

<h3>3. DCO 合规</h3>

<p>本项目遵循 <a href="https://github.com/baidu-baige/sglang-kunlun/blob/main/DCO">Developer Certificate of Origin</a>。</p>

<ul>
    <li>每个提交均包含 <code>Signed-off-by:</code> 行。</li>
    <li>使用 <code>git commit -s</code> 添加签署信息。</li>
</ul>

<h3>4. 评审</h3>

<p>维护者可要求重构代码、补充测试、说明设计取舍，或建议改进性能、稳定性及可维护性。</p>

</details>
