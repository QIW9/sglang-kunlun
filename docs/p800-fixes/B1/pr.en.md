<!-- Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved. -->

# [Bugfix][Platform][Attention] Expose the Kunlun attention choices on the standard launcher

## PR Description

[Related issue description and reproduction](https://github.com/QIW9/sglang-kunlun/blob/docs/p800-bugfixes/docs/p800-fixes/B1/issue.en.md) · [`9785864`](https://github.com/QIW9/sglang-kunlun/commit/9785864acab64f9c185783b6af0f44dbaa72f471) · [`main...fix/kunlun-attention-cli`](https://github.com/QIW9/sglang-kunlun/compare/main...fix/kunlun-attention-cli)

<!-- FIX #xxxx -->
<!-- Replace the placeholder with the assigned issue number and remove the comment delimiters when submitting. -->

### Problem and impact

With plugin discovery as documented, `python -m sglang.launch_server --attention-backend kunlun` exits with status 2 and `invalid choice: 'kunlun'`. The plugin launcher and runs omitting the explicit option get past parsing.

The failure occurs during argparse validation, before KV allocation. Inspect all three choices with `--help`, then launch with the same model directory.

### Implementation

Extend the existing post-construction hook by argument destination. Copy choices per action, avoid duplicates on repeated calls, preserve float16 KV aliases and leave unconstrained actions alone.

- [`sglang_kunlun/hooks/server_args.py`](https://github.com/QIW9/sglang-kunlun/blob/9785864acab64f9c185783b6af0f44dbaa72f471/sglang_kunlun/hooks/server_args.py)
- [`test/test_kunlun_attention_cli.py`](https://github.com/QIW9/sglang-kunlun/blob/9785864acab64f9c185783b6af0f44dbaa72f471/test/test_kunlun_attention_cli.py)

### Test environment and commands

TencentOS Server 3.2, two P800 OAM devices, driver 5.0.21.43. Python 3.10.22, SGLang 0.5.14, PyTorch 2.9.0+cu128 via torch_xmlir, kunlun_ops 0.1.204, xspeedgate_ops 1.4.0 and XCCL 3.1.8.1.

These commands assume a clean checkout with this fork as `origin` and a configured Kunlun runtime and plugin.

```bash
git fetch origin main fix/kunlun-attention-cli
git switch --detach origin/fix/kunlun-attention-cli
pre-commit run --from-ref origin/main --to-ref HEAD
pytest -q test/test_kunlun_attention_cli.py
pytest -q test
```

### Validation results

On the P800 host, `pytest -q test` passed all 8 tests on this branch. In a separate PyTorch 2.9.0 CPU environment, 4 passed and 4 skipped for device or optional dependency requirements.

- Two of the three parser tests failed before the fix. All three now pass. The real SGLang parser accepted two backend names on each of three flags plus `float16`, `half` and `bf16` for KV storage.
- B1 alone passed parsing and model loading, then encountered B2. With B2 applied, the standard launcher, a run specifying both phase flags and the explicit launcher all started. Each matched the CPU reference on 44/44 complete output ID sequences.

### Compatibility and limits

No platform environment variables are set and shared choices for other flags are unchanged. The `kunlun_dsv4` check covers parsing only. Model tests used `kunlun`.

---

## Checklist (Required)

- [x] All code changes pass the [`pre-commit`](https://github.com/baidu-baige/sglang-kunlun/blob/main/CONTRIBUTING.md) checks.
- [x] Commits are signed off using `git commit -s`.
- [x] The PR title is properly classified (see below).

---

## PR Type

- `[Bugfix]` – Bug fixes
- `[Platform]` – Platform activation and device integration
- `[Attention]` – Attention backends and KV-cache access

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
