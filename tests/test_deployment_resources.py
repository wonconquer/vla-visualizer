"""Regression coverage for bundled observations and on-demand rollout media."""

from hashlib import sha256
import os

import pytest
from streamlit.testing.v1 import AppTest

from vla_visualizer.config import ROOT
from vla_visualizer.data import so100
from vla_visualizer.execution.jobs import JobManager, atomic_json
from vla_visualizer.ui import simulation_page, workflow


def test_bundled_noncanonical_training_frame(tmp_path, monkeypatch):
    monkeypatch.delenv("VLA_DATASET_DIR", raising=False)
    assert so100.dataset_root() == ROOT / "assets/datasets/so100"
    assert "0" in so100.catalog()["episodes"]
    manager = JobManager(tmp_path)
    monkeypatch.setattr(workflow, "manager", lambda: manager)
    submitted = []
    monkeypatch.setattr(manager, "submit", lambda config, _: submitted.append(config))
    app = AppTest.from_file(ROOT / "app.py", default_timeout=45).run()
    app.radio(key="_learning_page").set_value("Advanced").run()
    app.radio(key="_experiment_track").set_value("Training and checkpoints").run()
    select = "education_scenario_training"
    app.selectbox(key=select).select("SO100 · dataset episode/frame exploration").run()
    app.slider(key="dataset_frame").set_value(120).run()
    assert not app.exception and not app.button(key="start_job").disabled
    obs = app.session_state["education_observation"]
    assert len(obs.images) == 2 and obs.provenance["frame_index"] == 120
    app.button(key="start_job").click().run()
    assert not app.exception and len(submitted) == 1
    cfg = submitted[0]
    assert (cfg.observation_mode, cfg.episode_index, cfg.frame_index) == ("dataset", 0, 120)
    row = so100.episode_rows(0)[120]
    chunk, mask = so100.target_chunk(0, 120)
    assert chunk[0].tolist() == row["action"] and not mask[0]

    monkeypatch.setenv("VLA_DATASET_DIR", str(tmp_path / "missing"))
    app.run()
    assert not app.exception and not app.button(key="start_job").disabled
    assert app.selectbox(key=select).options == ["SO100 · canonical baseline · episode 0 / frame 0"]
    assert any("exploration is unavailable" in item.value for item in app.info)


def record_job(manager, uid, owner, kind, state):
    path = manager.directory(uid)
    path.mkdir()
    atomic_json(path / "status.json", {
        "run_id": uid, "owner_hash": sha256(owner.encode()).hexdigest(),
        "kind": kind, "state": state,
    })
    return path


def test_delete_only_owned_finished_simulations(tmp_path):
    manager = JobManager(tmp_path / "jobs")
    saved = "1" * 32
    run = record_job(manager, saved, "ours", "simulation", "completed")
    shared = tmp_path / "shared"
    shared.write_bytes(b"protected")
    (run / "link").symlink_to(shared)
    os.link(shared, run / "hardlink")
    (run / "owned").write_bytes(b"owned")
    expected = sum((run / name).stat().st_blocks * 512 for name in ("status.json", "owned"))
    atomic_json(manager.root / ".record_retention.json", {"schema_version": 1, "archived": {saved: {}}})
    for uid, owner, kind, state, error in (
        ("2" * 32, "ours", "training", "completed", ValueError),
        ("3" * 32, "ours", "simulation", "running", ValueError),
        ("4" * 32, "other", "simulation", "completed", PermissionError),
    ):
        record_job(manager, uid, owner, kind, state)
        with pytest.raises(error):
            manager.delete_saved_simulation(uid, "ours")
        assert manager.directory(uid).exists()
    assert manager.delete_saved_simulation(saved, "ours") == expected
    assert not run.exists() and shared.read_bytes() == b"protected"
    assert saved not in manager._retention()["archived"]


def test_replay_opens_on_request_and_disappears_before_job_submission(tmp_path, monkeypatch):
    manager = JobManager(tmp_path)
    owner, saved, live = "student", "a" * 32, "b" * 32
    directory = record_job(manager, saved, owner, "simulation", "completed")
    (directory / "rollout.json").write_text("The listing must not parse this.")
    monkeypatch.setattr(workflow, "manager", lambda: manager)
    monkeypatch.setattr(simulation_page, "manager", lambda: manager)
    monkeypatch.setattr(simulation_page, "worker_readiness", lambda: {"start_blockers": []})
    reads = []
    monkeypatch.setattr(simulation_page, "render_rollout", lambda path: reads.append(path))
    submitted = []

    def submit(config, owner):
        submitted.append(config)
        record_job(manager, live, owner, "simulation", "starting")
        return live

    monkeypatch.setattr(manager, "submit", submit)
    app = AppTest.from_file(ROOT / "app.py", default_timeout=45)
    app.session_state["job_owner"] = owner
    app.session_state["learning_page"] = "Simulation"
    app.run()
    assert not app.exception and not app.get("video") and not reads
    app.button(key="open_simulation_replay").click().run()
    assert reads == [directory]
    app.button(key="start_simulation").click().run()
    assert not app.exception and app.session_state["active_job"] == live
    assert reads == [directory] and len(submitted) == 1
    assert "simulation_open_run" not in app.session_state and not app.get("video")


def test_checkpoint_checksum_precedes_policy_loading(tmp_path):
    from vla_visualizer.simulation.policy import verify_checkpoint_files

    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"fixed verification input")
    expected = {weights.name: sha256(weights.read_bytes()).hexdigest()}
    assert verify_checkpoint_files(tmp_path, expected, compact=True) == expected
    weights.write_bytes(b"modified verification input")
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_checkpoint_files(tmp_path, expected, compact=True)


def test_delete_requires_confirmation_and_closes_open_replay(tmp_path, monkeypatch):
    manager = JobManager(tmp_path)
    owner, saved = "student", "c" * 32
    directory = record_job(manager, saved, owner, "simulation", "completed")
    (directory / "rollout.json").write_text("{}")
    monkeypatch.setattr(workflow, "manager", lambda: manager)
    monkeypatch.setattr(simulation_page, "manager", lambda: manager)
    monkeypatch.setattr(simulation_page, "worker_readiness", lambda: {"start_blockers": []})
    monkeypatch.setattr(simulation_page, "render_rollout", lambda path: None)
    app = AppTest.from_file(ROOT / "app.py", default_timeout=30)
    app.session_state["job_owner"] = owner
    app.session_state["learning_page"] = "Simulation"
    app.run()
    app.button(key="open_simulation_replay").click().run()
    assert app.session_state["simulation_open_run"] == saved
    app.button(key="delete_simulation_replay").click().run()
    assert directory.exists()
    app.button(key=f"confirm_simulation_delete_{saved}").click().run()
    assert not app.exception and not directory.exists()
    assert "simulation_open_run" not in app.session_state
    assert "simulation_saved_choice" not in app.session_state
    assert any(saved in item.value and "Reclaimed" in item.value for item in app.success)
