<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Platform] Install Kunlun HTTP routes in every tokenizer worker

## PR Description

[Related issue description and reproduction](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B4/issue.en.md) · [`9e5d3e3`](https://github.com/QIW9/sglang-kunlun/commit/9e5d3e318d9ff6ae24d06bf0d245989802ebc179) · [`main...fix/kunlun-tokenizer-worker-routes`](https://github.com/QIW9/sglang-kunlun/compare/main...fix/kunlun-tokenizer-worker-routes)

<!-- FIX #xxxx -->
<!-- Replace the placeholder with the assigned issue number and remove the comment delimiters when submitting. -->

### Problem and impact

With two tokenizer workers, `/ready`, `/health_forward` and `/get_instance_info` return 404. Both `/health` and `/v1/models` return 200, and 44/44 generations match. Gateways relying on the missing routes cannot assess readiness or discover the instance.

Generation requests still succeed, so generation-only tests cannot detect missing readiness routes.

### Implementation

Set a temporary HTTP-only marker for multi-worker launches. The worker’s `sitecustomize` installs the routes idempotently after the app module loads. Restore the parent environment on return or exception. This avoids early Torch initialization and preserves platform discovery.

- [`sglang_kunlun/hooks/entrypoints/http_server.py`](https://github.com/QIW9/sglang-kunlun/blob/9e5d3e318d9ff6ae24d06bf0d245989802ebc179/sglang_kunlun/hooks/entrypoints/http_server.py)
- [`sitecustomize.py`](https://github.com/QIW9/sglang-kunlun/blob/9e5d3e318d9ff6ae24d06bf0d245989802ebc179/sitecustomize.py)
- [`test/test_kunlun_worker_routes.py`](https://github.com/QIW9/sglang-kunlun/blob/9e5d3e318d9ff6ae24d06bf0d245989802ebc179/test/test_kunlun_worker_routes.py)

### Test environment and commands

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

These commands assume a clean checkout with this fork as `origin` and a configured Kunlun runtime and plugin.

```bash
git fetch origin main fix/kunlun-tokenizer-worker-routes
git switch --detach origin/fix/kunlun-tokenizer-worker-routes
pre-commit run --from-ref origin/main --to-ref HEAD
pytest -q test/test_kunlun_worker_routes.py
pytest -q test
```

### Validation results

On the P800 host, `pytest -q test` passed all 14 tests on this branch. In a separate PyTorch 2.9.0 CPU environment, 10 passed and 4 skipped for device or optional dependency requirements.

- Nine new tests cover marker scope, exception cleanup, explicit-launch environment removal, callback ordering and route deduplication. Four failed before the fix.
- Tested the standard and explicit launchers with two workers, plus a single-worker control, with the core fixes applied. Separate persistent connections verified all six routes and the expected TP and DP values on each process.
- Each worker returned 200, then 507, then 200 on `/ready`. Liveness stayed at 200 while draining. All three runs matched on 44/44 generations each.

### Compatibility and limits

Tested uvicorn. Granian HTTP/2 and multi-node deployments were outside the run. The existing pre-warm-up 503 and health polling interval are preserved.

---

## Checklist (Required)

- [x] All code changes pass the [`pre-commit`](https://github.com/baidu-baige/sglang-kunlun/blob/main/CONTRIBUTING.md) checks.
- [x] Commits are signed off using `git commit -s`.
- [x] The PR title is properly classified (see below).

---

## PR Type

- `[Bugfix]` – Bug fixes
- `[Platform]` – Platform activation and device integration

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
