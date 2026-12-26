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
"""Keep launch grids late-bound without inspecting the signature per call."""

import importlib.util
import inspect
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


@pytest.fixture(scope="module")
def launcher():
    name = "kunlun_launcher_test_ops"
    path = Path(__file__).parents[1] / "sglang_kunlun/kernels/kernel_ops.py"
    spec = importlib.util.spec_from_file_location(name, path)
    ops = importlib.util.module_from_spec(spec)
    with patch.dict(
        sys.modules,
        {
            name: ops,
            "xspeedgate_ops": MagicMock(),
            "sglang_kunlun.kernels.dsv4_torch_shim": MagicMock(),
        },
    ):
        spec.loader.exec_module(ops)
    return ops.KernelLauncher


@pytest.mark.parametrize("with_grid", [True, False])
def test_signature_is_inspected_once(launcher, with_grid):
    def ordinary(x, **kwargs):
        return x, kwargs

    def indexed(x, *, grid=None, **kwargs):
        return x, grid, kwargs

    impl = indexed if with_grid else ordinary
    with patch.object(inspect, "signature", wraps=inspect.signature) as signature:
        kernel = launcher("example", impl)
        for size in (1, 8, 3):
            actual = kernel[(size,)](42, BLOCK=128)
            expected = (
                (42, (size,), {"BLOCK": 128}) if with_grid else (42, {"BLOCK": 128})
            )
            assert actual == expected
        assert signature.call_count == 1


def test_explicit_grid_and_direct_call(launcher):
    def impl(x, grid=None):
        return x, grid

    kernel = launcher("example", impl)
    a = kernel[(1,)]
    b = kernel[(2,)]
    assert b(7) == (7, (2,))
    assert a(8) == (8, (1,))
    assert a(9, grid=(17,)) == (9, (17,))
    assert kernel(10) == (10, None)
    assert kernel(11, grid=(3,)) == (11, (3,))


def test_callable_grid_is_not_evaluated(launcher):
    def impl(*, grid=None):
        return grid

    grid = MagicMock()
    kernel = launcher("example", impl)
    assert kernel[grid]() is grid
    grid.assert_not_called()
