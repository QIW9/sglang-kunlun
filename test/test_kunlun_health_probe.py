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
"""Exercise probe cleanup without starting an HTTP or inference server."""

import asyncio
import importlib.util
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest


@pytest.fixture
def probe(monkeypatch):
    path = Path(__file__).parents[1] / "sglang_kunlun/hooks/entrypoints/http_server.py"
    spec = importlib.util.spec_from_file_location("kunlun_http", path)
    module = importlib.util.module_from_spec(spec)
    registry = NS(
        HookType=NS(AROUND="around"), plugin_hook=lambda *a, **kw: lambda fn: fn
    )
    with patch.dict(
        sys.modules,
        {
            "sglang.srt.plugins.hook_registry": registry,
            "fastapi": NS(Request=object),
            "fastapi.responses": NS(Response=NS),
        },
    ):
        spec.loader.exec_module(module)

    routes = {}
    tm = NS(
        gracefully_exit=False,
        server_status="up",
        is_generation=True,
        server_args=NS(disaggregation_mode="null"),
        last_receive_tstamp=0,
        rid_to_state={"unrelated": object()},
    )
    hs = NS(
        app=NS(
            router=NS(routes=[]),
            add_api_route=lambda path, fn, **kw: routes.update({path: fn}),
        ),
        _global_state=NS(tokenizer_manager=tm),
        envs=NS(SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=NS(get=lambda: True)),
        HEALTH_CHECK_TIMEOUT=0.03,
        HEALTH_CHECK_RID_PREFIX="probe",
        GenerateReqInput=NS,
        EmbeddingReqInput=NS,
        ServerStatus=NS(Starting="starting", Up="up", UnHealthy="unhealthy"),
        DisaggregationMode=NS(NULL=NS(value="null")),
        FAKE_BOOTSTRAP_HOST="fake",
    )
    monkeypatch.setenv("AIAK_STOP_SIGNAL_DIR", "")
    module.install_routes(hs)

    async def call(path="/health_generate"):
        return await routes[path](NS(url=NS(path=path)))

    return tm, hs, call


def test_cancelled_probe_joins_child_and_removes_only_its_state(probe):
    tm, hs, call = probe

    async def check():
        started = asyncio.Event()
        done = asyncio.Event()

        async def generate(gri, request):
            tm.rid_to_state[gri.rid] = gri
            started.set()
            try:
                await asyncio.Event().wait()
                yield {}
            finally:
                await asyncio.sleep(0)
                done.set()

        tm.generate_request = generate
        outer = asyncio.create_task(call())
        await asyncio.wait_for(started.wait(), 1)
        outer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await outer
        assert done.is_set()
        assert list(tm.rid_to_state) == ["unrelated"]
        assert tm.server_status == "up"

    asyncio.run(check())


@pytest.mark.parametrize("heartbeat", [True, False])
def test_pending_probe_cleanup_after_heartbeat_or_timeout(probe, heartbeat):
    tm, hs, call = probe

    async def check():
        done = asyncio.Event()

        async def generate(gri, request):
            tm.rid_to_state[gri.rid] = gri
            if heartbeat:
                tm.last_receive_tstamp = time.time() + 0.001
            try:
                await asyncio.Event().wait()
                yield {}
            finally:
                await asyncio.sleep(0)
                done.set()

        tm.generate_request = generate
        result = await call()
        assert result.status_code == (200 if heartbeat else 503)
        assert done.is_set()
        assert list(tm.rid_to_state) == ["unrelated"]
        assert tm.server_status == ("up" if heartbeat else "unhealthy")

    asyncio.run(check())


def test_failed_generator_does_not_leak_an_unobserved_task_exception(probe):
    tm, hs, call = probe
    errors = []

    async def generate(gri, request):
        tm.rid_to_state[gri.rid] = gri
        raise RuntimeError("generation failed")
        yield {}

    async def check():
        asyncio.get_running_loop().set_exception_handler(
            lambda loop, info: errors.append(info)
        )
        tm.generate_request = generate
        assert (await call()).status_code == 503
        assert list(tm.rid_to_state) == ["unrelated"]
        assert tm.server_status == "unhealthy"

    asyncio.run(check())
    assert not errors


@pytest.mark.parametrize(
    "path,status,exit_flag,expected",
    [
        ("/health", "starting", False, 503),
        ("/health_generate", "up", True, 503),
        ("/health", "up", False, 200),
    ],
)
def test_early_response_does_not_launch_generation(
    probe, path, status, exit_flag, expected
):
    tm, hs, call = probe
    tm.server_status = status
    tm.gracefully_exit = exit_flag
    hs.envs.SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION.get = lambda: False
    assert asyncio.run(call(path)).status_code == expected
    assert list(tm.rid_to_state) == ["unrelated"]


@pytest.mark.parametrize(
    "path", ["/ready", "/health", "/health_forward", "/health_generate"]
)
def test_success_wakes_on_first_response(probe, path):
    tm, hs, call = probe
    hs.HEALTH_CHECK_TIMEOUT = 3

    async def generate(gri, request):
        tm.rid_to_state[gri.rid] = gri
        # A response can be delivered before the receive timestamp is updated.
        yield {}

    async def check():
        tm.generate_request = generate
        response = await asyncio.wait_for(call(path), timeout=0.5)
        assert response.status_code == 200
        assert list(tm.rid_to_state) == ["unrelated"]

    asyncio.run(check())


@pytest.mark.parametrize("raises", [True, False])
def test_no_response_does_not_signal_success(probe, raises):
    tm, hs, call = probe

    async def generate(gri, request):
        if raises:
            raise ValueError("probe")
        return
        yield {}

    tm.generate_request = generate
    assert asyncio.run(call()).status_code == 503
    assert tm.server_status == "unhealthy"


def test_quiet_probe_can_still_receive_a_later_heartbeat(probe):
    tm, hs, call = probe

    async def generate(gri, request):
        asyncio.get_running_loop().call_later(
            0.005, lambda: setattr(tm, "last_receive_tstamp", time.time())
        )
        return
        yield {}

    tm.generate_request = generate
    assert asyncio.run(call()).status_code == 200
