# Copyright (c) 2026 SGLang Kunlun Contributors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Test CLI choices without importing the platform runtime."""

import argparse
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest


@pytest.fixture
def hook():
    path = Path(__file__).parents[1] / "sglang_kunlun/hooks/server_args.py"
    spec = importlib.util.spec_from_file_location("server_args_kunlun", path)
    module = importlib.util.module_from_spec(spec)
    registry = SimpleNamespace(
        HookType=SimpleNamespace(AROUND="around"),
        plugin_hook=lambda *a, **kw: lambda fn: fn,
    )
    with patch.dict(sys.modules, {"sglang.srt.plugins.hook_registry": registry}):
        spec.loader.exec_module(module)
    return module.add_cli_args_kunlun


@pytest.mark.parametrize("backend", ["kunlun", "kunlun_dsv4"])
def test_attention_choices_are_local_and_idempotent(hook, backend):
    parser = argparse.ArgumentParser()
    shared = ["torch_native", "kunlun_dsv4"]
    flags = [
        "--attention-backend",
        "--prefill-attention-backend",
        "--decode-attention-backend",
    ]
    actions = [parser.add_argument(flag, choices=shared) for flag in flags]
    kv = parser.add_argument("--kv-cache-dtype", choices=("auto", "half"))
    other = parser.add_argument("--unrelated", choices=shared)
    marker = object()
    for _ in range(2):
        assert hook(lambda p: marker, parser) is marker
    assert shared == ["torch_native", "kunlun_dsv4"]
    assert other.choices is shared
    for action in actions:
        assert action.choices == [*shared, "kunlun"]
    assert kv.choices == ["auto", "half", "float16"]
    for flag in flags:
        args = parser.parse_args([flag, backend])
        assert getattr(args, flag[2:].replace("-", "_")) == backend
    with pytest.raises(SystemExit):
        parser.parse_args(["--attention-backend", "unknown"])


def test_unrestricted_choices_stay_unrestricted(hook):
    parser = argparse.ArgumentParser()

    def original(p):
        return p.add_argument("--attention-backend")

    action = hook(original, parser)
    assert action.choices is None
    assert (
        parser.parse_args(["--attention-backend", "third_party"]).attention_backend
        == "third_party"
    )
