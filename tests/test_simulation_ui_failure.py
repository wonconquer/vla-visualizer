"""Failed native workers must give the learner the available evidence."""

from hashlib import sha256

from streamlit.testing.v1 import AppTest

from vla_visualizer.config import ROOT
from vla_visualizer.execution.jobs import JobManager, atomic_json
from vla_visualizer.ui import workflow, simulation_page


def test_native_reset_error_reports_signal_and_no_pending_frame(tmp_path, monkeypatch):
    manager = JobManager(tmp_path)
    owner, job = "classroom-session", "a" * 32
    directory = manager.directory(job)
    directory.mkdir()
    atomic_json(directory / "status.json", {
        "run_id": job,
        "owner_hash": sha256(owner.encode()).hexdigest(),
        "kind": "simulation", "state": "failed",
        "created_unix": 1, "finished_unix": 2, "returncode": -11,
    })
    atomic_json(directory / "progress.json", {"phase": "LIBERO reset and headless camera rendering"})
    monkeypatch.setattr(workflow, "manager", lambda: manager)
    monkeypatch.setattr(simulation_page, "manager", lambda: manager)
    monkeypatch.setattr(simulation_page, "worker_readiness", lambda: {"start_blockers": []})
    app = AppTest.from_file(ROOT / "app.py", default_timeout=45)
    app.session_state["job_owner"] = owner
    app.session_state["active_job"] = job
    app.session_state["learning_page"] = "Simulation"
    app.run()
    assert not app.exception
    assert any("SIGSEGV, exit code -11" in box.value for box in app.error)
    assert any("ended before saving" in box.value for box in app.info)
    assert not any("will appear" in box.value for box in app.info)
