"""Readiness and cold-cache behavior without loading a policy."""

import importlib.machinery
import sys
from types import ModuleType, SimpleNamespace

import pytest

from vla_visualizer.simulation import compatibility, preparation


def test_missing_simulation_files_only_block_offline_start(monkeypatch, tmp_path):
    monkeypatch.setattr(compatibility, "package_versions", lambda: compatibility.REQUIRED_VERSIONS)
    monkeypatch.setitem(sys.modules, "mujoco", ModuleType("mujoco"))
    sys.modules["mujoco"].__spec__ = importlib.machinery.ModuleSpec("mujoco", None)
    monkeypatch.setenv("VLA_LIBERO_ASSETS", str(tmp_path / "assets"))
    monkeypatch.setenv("VLA_SIM_MODEL_CACHE", str(tmp_path / "hub"))
    monkeypatch.setenv("VLA_MODEL_CACHE", str(tmp_path / "baseline"))
    monkeypatch.delenv("MUJOCO_GL", raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setenv("VLA_DOWNLOAD_MODELS", "1")

    result = compatibility.preflight()
    assert result["asset_blockers"] and result["model_blockers"]
    assert not result["start_blockers"]
    assert not list(tmp_path.iterdir())

    monkeypatch.setenv("VLA_DOWNLOAD_MODELS", "0")
    assert "Required files are missing and downloads are disabled." in compatibility.preflight()["start_blockers"]


@pytest.mark.parametrize("cold", [True, False])
def test_simulation_prepares_files_only_as_needed(monkeypatch, tmp_path, cold):
    from vla_visualizer.simulation import environment

    monkeypatch.delenv("MUJOCO_GL", raising=False)
    monkeypatch.delenv("PYOPENGL_PLATFORM", raising=False)
    monkeypatch.delenv("LIBGL_ALWAYS_SOFTWARE", raising=False)
    report = {
        "start_blockers": [], "asset_blockers": ["missing"] if cold else [],
        "model_blockers": ["missing"] if cold else [],
        "render_backend": None, "versions": {}, "blockers": [],
    }
    monkeypatch.setattr(preparation, "preflight", lambda: report)
    events = []

    def render(output, *, cpu, backend, check_cancel):
        assert cpu and backend is None
        check_cancel()
        events.append("render")
        return {"selected_backend": "osmesa"}

    def import_libero():
        assert preparation.os.environ["PYOPENGL_PLATFORM"] == "osmesa"
        assert preparation.os.environ["LIBGL_ALWAYS_SOFTWARE"] == "1"
        events.append("import")

    monkeypatch.setattr(preparation, "probe_renderers", render)
    monkeypatch.setattr(environment, "import_libero", import_libero)
    monkeypatch.setitem(sys.modules, "lerobot.envs.libero", SimpleNamespace(LiberoEnv=type("Env", (), {})))
    monkeypatch.setattr(preparation, "prepare_assets", lambda **kwargs: events.append(("assets", kwargs["allow_download"])))
    monkeypatch.setattr(preparation, "prepare_models", lambda pair, **kwargs: events.append((pair, kwargs["allow_download"])))
    assert preparation.prepare_rollout(tmp_path, "cpu", progress=lambda phase: None, check_cancel=lambda: None) == "osmesa"
    assert events == ["render", "import"] + ([("assets", True), ("simulation", True)] if cold else [])
    assert (tmp_path / "simulation_setup.json").is_file()


def test_failed_renderer_stops_before_download_and_saves_cause(monkeypatch, tmp_path):
    from vla_visualizer.execution.jobs import read_json

    monkeypatch.setattr(preparation, "preflight", lambda: {
        "start_blockers": [], "versions": {}, "render_backend": None,
    })
    monkeypatch.setattr(preparation, "probe_renderers", lambda *args, **kwargs: {
        "selected_backend": None, "results": [
            {"backend": "osmesa", "stderr": "Traceback\nImportError: OSMesa unavailable\n"},
            {"backend": "egl", "error": "Rendering exceeded the 30-second limit"},
        ],
    })

    def no_download(*args, **kwargs):
        pytest.fail("A renderer failure must not start a download")

    monkeypatch.setattr(preparation, "prepare_assets", no_download)
    monkeypatch.setattr(preparation, "prepare_models", no_download)
    with pytest.raises(RuntimeError, match="osmesa: ImportError: OSMesa unavailable"):
        preparation.prepare_rollout(
            tmp_path, "cpu", progress=lambda phase: None, check_cancel=lambda: None,
        )
    assert read_json(tmp_path / "simulation_setup.json")["stages"]["rendering"]["status"] == "stopped"
