<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Platform] 在每个 tokenizer worker 中安装昆仑 HTTP 路由

## PR Description · 变更说明

[对应的 Issue 描述与复现步骤](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B4/issue.zh-CN.md) · [`9e5d3e3`](https://github.com/QIW9/sglang-kunlun/commit/9e5d3e318d9ff6ae24d06bf0d245989802ebc179) · [`main...fix/kunlun-tokenizer-worker-routes`](https://github.com/QIW9/sglang-kunlun/compare/main...fix/kunlun-tokenizer-worker-routes)

<!-- FIX #xxxx -->
<!-- 提交到目标仓库时，请用已分配的正式 Issue 编号替换上方占位并移除注释。 -->

### Problem and impact · 问题与影响

使用两个 tokenizer worker 时，`/ready`、`/health_forward` 和 `/get_instance_info` 都返回 404。`/health` 和 `/v1/models` 仍返回 200，生成结果 44/44 正确。依赖这些路由的网关无法判断实例是否可用。

同一服务的生成请求仍然成功，单靠生成测试无法发现就绪路由缺失。

### Implementation · 修复方案

多 worker 启动期间临时传递仅用于 HTTP 的标记，由子进程的 `sitecustomize` 在应用模块完成导入后幂等挂载路由。父进程正常返回或抛异常时恢复原环境。没有提前导入 torch 或强制选择平台。

- [`sglang_kunlun/hooks/entrypoints/http_server.py`](https://github.com/QIW9/sglang-kunlun/blob/9e5d3e318d9ff6ae24d06bf0d245989802ebc179/sglang_kunlun/hooks/entrypoints/http_server.py)
- [`sitecustomize.py`](https://github.com/QIW9/sglang-kunlun/blob/9e5d3e318d9ff6ae24d06bf0d245989802ebc179/sitecustomize.py)
- [`test/test_kunlun_worker_routes.py`](https://github.com/QIW9/sglang-kunlun/blob/9e5d3e318d9ff6ae24d06bf0d245989802ebc179/test/test_kunlun_worker_routes.py)

### Test environment and commands · 测试环境与命令

TencentOS Server 3.2，双卡 P800 OAM，驱动 5.0.21.43。Python 3.10.22，SGLang 0.5.14，PyTorch 2.9.0+cu128 经 torch_xmlir 适配，kunlun_ops 0.1.204，xspeedgate_ops 1.4.0，XCCL 3.1.8.1。

以下命令假设 `origin` 指向该 fork，已配置昆仑运行时和插件，工作区干净。

```bash
git fetch origin main fix/kunlun-tokenizer-worker-routes
git switch --detach origin/fix/kunlun-tokenizer-worker-routes
pre-commit run --from-ref origin/main --to-ref HEAD
pytest -q test/test_kunlun_worker_routes.py
pytest -q test
```

### Validation results · 验证结果

该分支在 P800 环境运行 `pytest -q test`，14 项通过。独立的 PyTorch 2.9.0 CPU 环境中，10 项通过，4 项因设备或可选依赖要求跳过。

- 9 个新测试覆盖标记作用域、异常恢复、显式入口的变量清理、钩子触发顺序和路由去重。修复前有 4 个失败。
- 在核心修复组合上分别验证标准入口双 worker、显式入口双 worker 和单 worker。用独立长连接核对每个进程，六个路由均返回 200，实例信息包含正确的 TP 和 DP 配置。
- 每个进程均验证 `/ready` 从 200 到 507 再到 200，停止接流量时 `/health` 仍为 200。三组生成分别为 44/44。

### Compatibility and limits · 兼容性与验证边界

本次覆盖 uvicorn。未验证 Granian HTTP/2 或多机部署。预热完成前的 503 属于原有就绪逻辑，未改变探针的轮询间隔。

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
