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
"""The route hook must survive spawn without forcing runtime discovery."""

import importlib.util
import os
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

ROOT = Path(__file__).parents[1]
FLAG = "SGLANG_KUNLUN_HTTP_WORKER"
HTTP = "sglang.srt.entrypoints.http_server"


@pytest.fixture
def server(monkeypatch):
    path = ROOT / "sglang_kunlun/hooks/entrypoints/http_server.py"
    spec = importlib.util.spec_from_file_location("kunlun_http", path)
    module = importlib.util.module_from_spec(spec)
    registry = SimpleNamespace(
        HookType=SimpleNamespace(AROUND="around"),
        plugin_hook=lambda *a, **kw: lambda fn: fn,
    )
    with patch.dict(
        sys.modules,
        {
            "sglang.srt.plugins.hook_registry": registry,
            "fastapi": SimpleNamespace(Request=object),
            "fastapi.responses": SimpleNamespace(Response=object),
        },
    ):
        spec.loader.exec_module(module)
    monkeypatch.setattr(module, "pin_nccl_port", lambda _: None)
    monkeypatch.setattr(module, "start_long_context_warmup", lambda _: None)
    return module


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("previous", [None, "custom"])
def test_launch_marks_only_multiworker_and_restores_env(
    server, monkeypatch, workers, previous
):
    monkeypatch.delenv(FLAG, raising=False)
    if previous is not None:
        monkeypatch.setenv(FLAG, previous)
    monkeypatch.setattr(server, "install_routes", lambda: None)
    args = SimpleNamespace(tokenizer_worker_num=workers)
    expected = "1" if workers > 1 else previous

    def original(server_args):
        assert os.environ.get(FLAG) == expected
        return server_args

    assert server.launch_server_kunlun(original, args) is args
    assert os.environ.get(FLAG) == previous

    def fail(server_args):
        assert os.environ.get(FLAG) == expected
        raise RuntimeError("test launch")

    with pytest.raises(RuntimeError, match="test launch"):
        server.launch_server_kunlun(fail, server_args=args)
    assert os.environ.get(FLAG) == previous


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_sitecustomize_worker_hook_is_http_only(monkeypatch, explicit, enabled):
    for key in (
        FLAG,
        "SGLANG_KUNLUN_EXPLICIT_LAUNCH",
        "SGLANG_PLATFORM",
        "SGLANG_USE_XPU",
    ):
        monkeypatch.delenv(key, raising=False)
    if explicit:
        monkeypatch.setenv("SGLANG_KUNLUN_EXPLICIT_LAUNCH", "1")
        monkeypatch.setenv("SGLANG_PLATFORM", "kunlun")
    if enabled:
        monkeypatch.setenv(FLAG, "1")
    monkeypatch.setattr(sys, "meta_path", sys.meta_path.copy())
    old_path = sys.meta_path.copy()
    state = runpy.run_path(str(ROOT / "sitecustomize.py"))
    assert "SGLANG_PLATFORM" not in os.environ
    if not enabled:
        assert sys.meta_path == old_path
        return
    finder = sys.meta_path[0]
    assert isinstance(finder, state["_KunlunFinder"])
    assert finder.find_spec("sglang.srt.server_args") is None
    marker = []

    class DummyLoader:
        def exec_module(self, module):
            marker.append("loaded")

    stub = SimpleNamespace(
        find_spec=lambda name, path, target: SimpleNamespace(loader=DummyLoader())
    )
    monkeypatch.setattr(sys, "meta_path", [finder, stub])
    routes = SimpleNamespace(install_routes=lambda m: marker.append(m))
    monkeypatch.setitem(
        sys.modules, "sglang_kunlun.hooks.entrypoints.http_server", routes
    )
    app = object()
    finder.find_spec(HTTP).loader.exec_module(app)
    assert marker == ["loaded", app]


def test_install_routes_preserves_other_paths_and_is_idempotent(server):
    routes = SimpleNamespace(
        routes=[SimpleNamespace(path="/health"), SimpleNamespace(path="/generate")]
    )

    def add(path, handler, methods):
        assert methods == ["GET"]
        routes.routes.append(SimpleNamespace(path=path))

    hs = SimpleNamespace(app=SimpleNamespace(router=routes, add_api_route=add))
    server.install_routes(hs)
    server.install_routes(hs)
    assert sorted(r.path for r in routes.routes) == sorted(
        [
            "/health",
            "/health_forward",
            "/health_generate",
            "/ready",
            "/get_instance_info",
            "/generate",
        ]
    )
