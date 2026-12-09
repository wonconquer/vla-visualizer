"""Check the environment of the child that loads the native robot controller."""

import json
import sys

import pytest

from scripts.render_probe import _run_candidate


@pytest.mark.parametrize("backend", ["egl", "osmesa"])
@pytest.mark.parametrize("cpu", [True, False])
def test_cpu_worker_disables_controller_jit_before_import(monkeypatch, backend, cpu):
    monkeypatch.delenv("NUMBA_DISABLE_JIT", raising=False)
    monkeypatch.delenv("LIBGL_ALWAYS_SOFTWARE", raising=False)
    command = [sys.executable, "-c", (
        "import json, os; print(json.dumps([os.getenv(key) for key in "
        "('MUJOCO_GL', 'PYOPENGL_PLATFORM', 'LIBGL_ALWAYS_SOFTWARE', 'NUMBA_DISABLE_JIT')]))"
    )]
    result = _run_candidate(command, backend, cpu=cpu, timeout=10, check_cancel=lambda: None)
    assert result["returncode"] == 0
    expected = "1" if cpu else None
    assert json.loads(result["stdout"]) == [backend, backend, expected, expected]
