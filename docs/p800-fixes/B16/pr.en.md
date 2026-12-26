<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Platform] Join generation tasks when health probes exit

## PR Description

[Related issue description and reproduction](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B16/issue.en.md) · [`fde402c`](https://github.com/QIW9/sglang-kunlun/commit/fde402c0c98e9e4c9f62347659866898adc31f6b) · [`main...fix/kunlun-health-probe-cleanup`](https://github.com/QIW9/sglang-kunlun/compare/main...fix/kunlun-health-probe-cleanup)

<!-- FIX #xxxx -->
<!-- Replace the placeholder with the assigned issue number and remove the comment delimiters when submitting. -->

### Problem and impact

The generation probe starts a child task. Cancellation while waiting can skip both child cancellation and removal of the matching request entry. Even on heartbeat success or timeout, requesting cancellation alone lets the handler return before asynchronous generator cleanup finishes.

Keep an unrelated request alive and yield once in the generator’s finally block to distinguish requesting cancellation from completing cleanup.

### Implementation

Wrap the wait and return paths in `try/finally`. Cancel the generation task and await `asyncio.gather(..., return_exceptions=True)`. An inner finally removes only this request ID. Preserve the one-second heartbeat interval, timeout and early returns.

- [`sglang_kunlun/hooks/entrypoints/http_server.py`](https://github.com/QIW9/sglang-kunlun/blob/fde402c0c98e9e4c9f62347659866898adc31f6b/sglang_kunlun/hooks/entrypoints/http_server.py)
- [`test/test_kunlun_health_probe.py`](https://github.com/QIW9/sglang-kunlun/blob/fde402c0c98e9e4c9f62347659866898adc31f6b/test/test_kunlun_health_probe.py)

### Test environment and commands

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

These commands assume a clean checkout with this fork as `origin` and a configured Kunlun runtime and plugin.

```bash
git fetch origin main fix/kunlun-health-probe-cleanup
git switch --detach origin/fix/kunlun-health-probe-cleanup
pre-commit run --from-ref origin/main --to-ref HEAD
pytest -q test/test_kunlun_health_probe.py
pytest -q test
```

### Validation results

On the P800 host, `pytest -q test` passed all 12 tests on this branch. In a separate PyTorch 2.9.0 CPU environment, 8 passed and 4 skipped for device or optional dependency requirements.

- Three of seven new cases failed originally. Cancellation, heartbeat, timeout, generator failure, startup, graceful shutdown and lightweight liveness checks now pass.
- After integrating with B4, single- and dual-worker deployments each matched all 44 generation cases. Six routes on each worker returned 200. Readiness changed to 507 during drain and returned to 200 on recovery.

### Compatibility and limits

Ordinary generation and probe timeout settings are unchanged. Deterministic asynchronous tests exercise cancellation. Live service tests cover normal operation and draining. O7 addresses response latency separately.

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
