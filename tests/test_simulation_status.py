"""An exported run's initial cache state is independent of its final readiness."""
from hashlib import sha256
from io import BytesIO
import json
import zipfile

import pytest

from vla_visualizer.execution.jobs import JobManager, atomic_json, initial_model_cache_state
from vla_visualizer.execution.supervisor import supervise


def test_initial_cache_report_survives_model_preparation(tmp_path):
    atomic_json(tmp_path / "preflight.json", {"model_blockers": []})
    assert initial_model_cache_state(tmp_path) is None
    for label, expected in (("cached", True), ("prepared", False), ("stopped", None)):
        atomic_json(
            tmp_path / "simulation_setup.json", {"stages": {"checkpoint": {"status": label}}}
        )
        assert initial_model_cache_state(tmp_path) is expected
    atomic_json(tmp_path / "initial_preflight.json", {"model_blockers": ["missing weights"]})
    assert initial_model_cache_state(tmp_path) is False
    atomic_json(tmp_path / "initial_preflight.json", {"model_blockers": []})
    assert initial_model_cache_state(tmp_path) is True


@pytest.mark.parametrize(("kind", "limit"), [("simulation", 2250), ("libero_training", 256)])
def test_terminal_status_preserves_start_time_and_small_host_limit(tmp_path, monkeypatch, kind, limit):
    import shutil

    monkeypatch.setattr("resource.setrlimit", lambda *_: None)
    monkeypatch.setenv("VLA_MAX_RSS_MB", "16384")
    monkeypatch.setenv("VLA_SIM_CPU_PROFILE", "compact")
    atomic_json(tmp_path / "status.json", {"state": "queued"})
    atomic_json(tmp_path / "config.json", {"kind": kind, "device": "cpu", "max_seconds": 30})
    # A no-op executable exercises the supervisor lifecycle without a model or simulator.
    supervise(tmp_path, shutil.which("true"))
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["state"] == "completed"
    assert status["started_unix"] <= status["finished_unix"]
    assert status["worker_limit_mib"] == limit
    assert status["largest_worker_process_rss_kib"] > 0


def test_old_export_corrects_post_download_cache_flag(tmp_path):
    manager = JobManager(tmp_path)
    job = "2" * 32
    directory = manager.directory(job)
    directory.mkdir()
    atomic_json(directory / "status.json", {
        "owner_hash": sha256(b"test").hexdigest(), "kind": "simulation",
        "state": "completed", "run_id": job, "model_files_present_at_preflight": True,
    })
    atomic_json(directory / "simulation_setup.json", {"stages": {"checkpoint": {"status": "prepared"}}})
    with zipfile.ZipFile(BytesIO(manager.export(job, "test"))) as archive:
        status = json.loads(archive.read("status.json"))
    assert status["model_files_present_at_preflight"] is False
    assert "owner_hash" not in status


def test_libero_training_exports_only_its_completed_delta(tmp_path):
    manager = JobManager(tmp_path)
    job = "3" * 32
    directory = manager.directory(job)
    checkpoint = directory / "checkpoint"
    checkpoint.mkdir(parents=True)
    for name in ("manifest.json", "delta.safetensors", "full_model.safetensors"):
        (checkpoint / name).write_bytes(b"fixture")
    for state in ("completed", "failed"):
        atomic_json(directory / "status.json", {
            "owner_hash": sha256(b"test").hexdigest(), "kind": "libero_training",
            "state": state, "run_id": job,
        })
        with zipfile.ZipFile(BytesIO(manager.export(job, "test"))) as archive:
            names = set(archive.namelist())
        expected = {"status.json"}
        if state == "completed":
            expected.update({"checkpoint/manifest.json", "checkpoint/delta.safetensors"})
        assert names == expected
