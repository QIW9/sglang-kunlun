<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Platform] 生成式探针收到响应后立即返回

## PR Description · 变更说明

[对应的 Issue 描述与复现步骤](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/O7/issue.zh-CN.md) · [`40ba2d6`](https://github.com/QIW9/sglang-kunlun/commit/40ba2d6bd8071851f01a62ebc1170444493029b5) · [`fix/kunlun-health-probe-cleanup...perf/kunlun-health-probe-wakeup`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-health-probe-cleanup...perf/kunlun-health-probe-wakeup)

本次改动以 [`fix/kunlun-health-probe-cleanup`](https://github.com/QIW9/sglang-kunlun/tree/fde402c0c98e9e4c9f62347659866898adc31f6b) 为基线。分开提交时请先合入该分支包含的前置修复。

<!-- FIX #xxxx -->
<!-- 提交到目标仓库时，请用已分配的正式 Issue 编号替换上方占位并移除注释。 -->

### Problem and impact · 问题与影响

生成式探针创建单 token 任务后先固定等待一秒，增加就绪检测耗时。清理修复后的基线中，普通单 token 请求中位数为 38.52 ms，四个探针均约 1002 ms。需要保留通过真实生成检查模型的能力。

保持生成式检查开启，使用同一模型、相同启动参数和本地回环客户端，分开统计探针和普通单 token 生成。

### Implementation · 实现方案

用 `asyncio.wait` 等待生成任务，以 1 秒和剩余超时两者的较小值为上限。仅收到数据或心跳时返回成功。已结束的空流和异常流按间隔等待，避免忙循环。使用单调时钟计算剩余时间，沿用 B16 的取消与清理逻辑。

- [`sglang_kunlun/hooks/entrypoints/http_server.py`](https://github.com/QIW9/sglang-kunlun/blob/40ba2d6bd8071851f01a62ebc1170444493029b5/sglang_kunlun/hooks/entrypoints/http_server.py)
- [`test/test_kunlun_health_probe.py`](https://github.com/QIW9/sglang-kunlun/blob/40ba2d6bd8071851f01a62ebc1170444493029b5/test/test_kunlun_health_probe.py)

### Test environment and commands · 测试环境与命令

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

以下命令假设 `origin` 指向该 fork，已配置昆仑运行时和插件，工作区干净。

```bash
git fetch origin fix/kunlun-health-probe-cleanup perf/kunlun-health-probe-wakeup
git switch --detach origin/perf/kunlun-health-probe-wakeup
pre-commit run --from-ref origin/fix/kunlun-health-probe-cleanup --to-ref HEAD
pytest -q test/test_kunlun_health_probe.py
pytest -q test
```

### Validation results · 验证结果

该分支在 P800 环境运行 `pytest -q test`，19 项通过。独立的 PyTorch 2.9.0 CPU 环境中，15 项通过，4 项因设备或可选依赖要求跳过。

- 新增 7 项中的 4 项在仅含 B16 的基线上失败。改后原有 7 项和新增 7 项探针测试全部通过。
- 双卡集成版的 `/ready`、`/health_forward`、`/health_generate`、`/health` 中位数由 1001.91、1001.90、1002.33、1002.05 ms 降至 35.09、34.73、35.09、34.77 ms。独立重启后为 34.26、33.96、34.15、33.95 ms。两轮 60 次请求均返回 200。
- 两次单 worker 和一次双 worker 各 44/44 生成匹配。两个 worker 在摘流期间就绪状态均为 507，恢复后回到 200。

### Compatibility and limits · 兼容性与验证边界

数据衡量空闲服务的探针延迟。普通单 token 生成两轮中位数为 36.10 和 33.86 ms，不据此推算业务吞吐或繁忙集群的尾延迟。

---

## Checklist (Required) · 必填检查清单

- [x] 所有变更文件已通过 [`pre-commit`](https://github.com/baidu-baige/sglang-kunlun/blob/main/CONTRIBUTING.md) 检查。
- [x] 使用 `git commit -s` 签署提交。
- [x] PR 标题已使用下列分类前缀。

---

## PR Type · 变更类型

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
