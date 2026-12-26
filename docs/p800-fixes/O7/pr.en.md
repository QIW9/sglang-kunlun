<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Platform] Wake generation probes on the first response

## PR Description

[Related issue description and reproduction](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/O7/issue.en.md) · [`40ba2d6`](https://github.com/QIW9/sglang-kunlun/commit/40ba2d6bd8071851f01a62ebc1170444493029b5) · [`fix/kunlun-health-probe-cleanup...perf/kunlun-health-probe-wakeup`](https://github.com/QIW9/sglang-kunlun/compare/fix/kunlun-health-probe-cleanup...perf/kunlun-health-probe-wakeup)

The diff starts at [`fix/kunlun-health-probe-cleanup`](https://github.com/QIW9/sglang-kunlun/tree/fde402c0c98e9e4c9f62347659866898adc31f6b). When submitting individually, land its prerequisites first.

<!-- FIX #xxxx -->
<!-- Replace the placeholder with the assigned issue number and remove the comment delimiters when submitting. -->

### Problem and impact

A generation probe starts a one-token task and then waits a fixed second before checking for progress. On the cleanup baseline, a one-token request takes a median 38.52 ms and each probe takes roughly 1002 ms. Deployment checks still need to exercise model generation.

Leave generation checks enabled. Keep the model, launch parameters and loopback client fixed and measure probes separately from ordinary one-token generation.

### Implementation

Wait on the generation task with `asyncio.wait`, capped at one second or the remaining timeout, whichever is smaller. Return success only after data or a heartbeat. Wait between checks for finished empty or failed streams to avoid spinning. Use a monotonic deadline and preserve B16 cancellation and cleanup.

- [`sglang_kunlun/hooks/entrypoints/http_server.py`](https://github.com/QIW9/sglang-kunlun/blob/40ba2d6bd8071851f01a62ebc1170444493029b5/sglang_kunlun/hooks/entrypoints/http_server.py)
- [`test/test_kunlun_health_probe.py`](https://github.com/QIW9/sglang-kunlun/blob/40ba2d6bd8071851f01a62ebc1170444493029b5/test/test_kunlun_health_probe.py)

### Test environment and commands

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

These commands assume a clean checkout with this fork as `origin` and a configured Kunlun runtime and plugin.

```bash
git fetch origin fix/kunlun-health-probe-cleanup perf/kunlun-health-probe-wakeup
git switch --detach origin/perf/kunlun-health-probe-wakeup
pre-commit run --from-ref origin/fix/kunlun-health-probe-cleanup --to-ref HEAD
pytest -q test/test_kunlun_health_probe.py
pytest -q test
```

### Validation results

On the P800 host, `pytest -q test` passed all 19 tests on this branch. In a separate PyTorch 2.9.0 CPU environment, 15 passed and 4 skipped for device or optional dependency requirements.

- Four of seven additional cases failed with B16 alone. All seven existing and seven new probe cases now pass.
- On the two-device integration, median `/ready`, `/health_forward`, `/health_generate` and `/health` latencies fell from 1001.91, 1001.90, 1002.33 and 1002.05 ms to 35.09, 34.73, 35.09 and 34.77 ms. After a fresh restart, medians were 34.26, 33.96, 34.15 and 33.95 ms. All 60 requests across both runs returned 200.
- Both single-worker runs and one dual-worker run each matched 44/44 generation outputs. Readiness on both workers returned 507 while draining and 200 after recovery.

### Compatibility and limits

These measurements describe probe latency on an idle service. Ordinary one-token generation medians were 36.10 and 33.86 ms. They do not establish application throughput or tail latency under load.

---

## Checklist (Required)

- [x] All code changes pass the [`pre-commit`](https://github.com/baidu-baige/sglang-kunlun/blob/main/CONTRIBUTING.md) checks.
- [x] Commits are signed off using `git commit -s`.
- [x] The PR title is properly classified (see below).

---

## PR Type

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
