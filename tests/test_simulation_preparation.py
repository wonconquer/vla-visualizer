"""Readiness and cold-cache behavior without loading a policy."""

import importlib.machinery
import sys
from types import ModuleType
from pathlib import Path
import json
import subprocess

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
    assert (
        "Required files are missing and downloads are disabled."
        in compatibility.preflight()["start_blockers"]
    )


@pytest.mark.parametrize("cold", [True, False])
def test_simulation_prepares_files_only_as_needed(monkeypatch, tmp_path, cold):
    monkeypatch.delenv("MUJOCO_GL", raising=False)
    monkeypatch.delenv("PYOPENGL_PLATFORM", raising=False)
    monkeypatch.delenv("LIBGL_ALWAYS_SOFTWARE", raising=False)
    report = {
        "start_blockers": [],
        "asset_blockers": ["missing"] if cold else [],
        "model_blockers": ["missing"] if cold else [],
        "render_backend": None,
        "versions": {},
        "blockers": [],
    }
    monkeypatch.setattr(preparation, "preflight", lambda: report)
    events = []

    def render(output, *, cpu, backend, check_cancel):
        assert cpu and backend is None
        check_cancel()
        events.append("render")
        return {"selected_backend": "osmesa"}

    def verify_scene(directory, lightweight, *, cpu, seed, check_cancel):
        check_cancel()
        assert cpu and seed == 42 and lightweight["selected_backend"] == "osmesa"
        events.append("reset")
        return {"selected_backend": "egl"}

    published = []
    monkeypatch.setattr(preparation, "probe_renderers", render)
    monkeypatch.setattr(preparation, "probe_task_renderers", verify_scene)
    monkeypatch.setattr(
        preparation,
        "prepare_assets",
        lambda **kwargs: events.append(("assets", kwargs["allow_download"])),
    )
    monkeypatch.setattr(
        preparation,
        "prepare_models",
        lambda pair, **kwargs: events.append((pair, kwargs["allow_download"])),
    )
    selected = preparation.prepare_rollout(
        tmp_path,
        "cpu",
        seed=42,
        progress=lambda phase, **values: published.append(values),
        check_cancel=lambda: None,
    )
    assert selected == preparation.os.environ["PYOPENGL_PLATFORM"] == "egl"
    assert events == ["render"] + ([("assets", True)] if cold else []) + ["reset"] + (
        [("simulation", True)] if cold else []
    )
    assert published[-1]["latest_scene"] == "verified_reset/first_scene.png"
    assert published[-1]["simulator_control_step"] == 0
    assert (tmp_path / "simulation_setup.json").is_file()


def test_failed_renderer_stops_before_download_and_saves_cause(monkeypatch, tmp_path):
    from vla_visualizer.execution.jobs import read_json

    monkeypatch.setattr(
        preparation,
        "preflight",
        lambda: {
            "start_blockers": [],
            "versions": {},
            "render_backend": None,
        },
    )
    monkeypatch.setattr(
        preparation,
        "probe_renderers",
        lambda *args, **kwargs: {
            "selected_backend": None,
            "results": [
                {"backend": "osmesa", "stderr": "Traceback\nImportError: OSMesa unavailable\n"},
                {"backend": "egl", "error": "Rendering exceeded the 30-second limit"},
            ],
        },
    )

    def no_download(*args, **kwargs):
        pytest.fail("A renderer failure must not start a download")

    monkeypatch.setattr(preparation, "prepare_assets", no_download)
    monkeypatch.setattr(preparation, "prepare_models", no_download)
    with pytest.raises(RuntimeError, match="osmesa: ImportError: OSMesa unavailable"):
        preparation.prepare_rollout(
            tmp_path,
            "cpu",
            progress=lambda phase: None,
            check_cancel=lambda: None,
        )
    assert (
        read_json(tmp_path / "simulation_setup.json")["stages"]["rendering"]["status"] == "stopped"
    )


@pytest.mark.parametrize("pinned", [False, True])
def test_task_reset_native_failure_falls_back_only_when_unpinned(tmp_path, monkeypatch, pinned):
    from scripts import render_probe

    attempted = []

    def run(command, **kwargs):
        backend = kwargs["env"]["MUJOCO_GL"]
        assert kwargs["env"]["PYTHONFAULTHANDLER"] == "1"
        assert kwargs["env"]["PYOPENGL_PLATFORM"] == backend
        if command[1] == "-c":
            return subprocess.CompletedProcess(command, 0, '{"rendered":true}', "")
        attempted.append(backend)
        stage = Path(command[command.index("--output") + 1])
        assert command[command.index("--seed") + 1] == "23"
        # Even a native crash during cleanup can leave output files behind.
        (stage / "first_scene.png").write_bytes(backend.encode())
        (stage / "first_scene.json").write_text(
            json.dumps(
                {
                    "seed": 23,
                    "backend": backend,
                    "camera_shapes": {"image": [256, 256, 3], "image2": [256, 256, 3]},
                }
            )
        )
        if backend == "osmesa":
            return subprocess.CompletedProcess(
                command, -11, "", "Fatal Python error: Segmentation fault\nstack"
            )
        return subprocess.CompletedProcess(command, 0, "done", "")

    monkeypatch.setattr(subprocess, "run", run)
    primitive = render_probe.probe_renderers(
        tmp_path / "render_probe.json", cpu=True, backend="osmesa" if pinned else None
    )
    result = render_probe.probe_task_renderers(tmp_path, primitive, cpu=True, seed=23)
    assert result == json.loads((tmp_path / "task_render_probe.json").read_text())
    assert result["results"][0]["signal"] == "SIGSEGV"
    assert result["results"][0]["returncode"] == -11
    assert result["results"][0]["stderr"].endswith("fault\nstack")
    verified = tmp_path / "verified_reset" / "first_scene.png"
    assert attempted == (["osmesa"] if pinned else ["osmesa", "egl"])
    if pinned:
        assert result["selected_backend"] is None and not verified.exists()
    else:
        assert result["selected_backend"] == "egl" and verified.read_bytes() == b"egl"


def test_genuine_reset_excludes_spatially_uniform_camera(tmp_path, monkeypatch):
    import numpy as np
    from scripts.simulation_diagnostics import reset_scene
    from vla_visualizer.simulation import environment

    closed = []
    image = np.zeros((256, 256, 3), dtype=np.uint8)
    image[1, 1] = 255
    blank = np.zeros_like(image)
    blank[:, :, 0] = 255  # Uniform red still has different min/max across RGB channels.

    class BlankWrist:
        def reset(self, seed):
            assert seed == 5
            return {"pixels": {"image": image, "image2": blank}}, {}

        def close(self):
            closed.append(True)

    monkeypatch.setattr(environment, "LiberoEnvironment", BlankWrist)
    with pytest.raises(ValueError, match="image2"):
        reset_scene(tmp_path, seed=5)
    assert closed and not (tmp_path / "first_scene.png").exists()
