"""Exercise instruction and checkpoint transfers across Streamlit page reruns."""

from hashlib import sha256

from streamlit.testing.v1 import AppTest

from vla_visualizer.config import ROOT
from vla_visualizer.execution.jobs import JobManager, atomic_json
from vla_visualizer.simulation.compatibility import MODEL
from vla_visualizer.simulation.tasks import task_spec
from vla_visualizer.ui import simulation_page, workflow


def _app(tmp_path, monkeypatch):
    manager = JobManager(tmp_path)
    monkeypatch.setattr(workflow, "manager", lambda: manager)
    monkeypatch.setattr(simulation_page, "manager", lambda: manager)
    monkeypatch.setattr(simulation_page, "worker_readiness", lambda *args: {"start_blockers": []})
    jobs = []

    def capture(config, owner):
        jobs.append(config)
        raise RuntimeError("Captured submission")

    monkeypatch.setattr(manager, "submit", capture)
    app = AppTest.from_file(ROOT / "app.py", default_timeout=45)
    app.session_state["job_owner"] = "user"
    return app, manager, jobs


def test_authored_instruction_reaches_rollout_once(tmp_path, monkeypatch):
    app, _, jobs = _app(tmp_path, monkeypatch)
    app.session_state["learning_page"] = "Intermediate"
    app.run()
    app.radio(key="intermediate_activity").set_value("Run a LIBERO instruction").run()
    assert app.selectbox(key="_intermediate_libero_policy").value == MODEL
    app.selectbox(key="_intermediate_libero_task").set_value(1).run()
    assert app.text_input(key="_intermediate_libero_instruction").value == task_spec(1).instruction
    wording = "Put the black bowl next to the ramekin on the plate."
    app.text_input(key="_intermediate_libero_instruction").set_value(wording).run()
    app.number_input(key="_intermediate_libero_seed").set_value(17).run()
    app.button(key="intermediate_libero_run").click().run()
    assert not app.exception
    assert app.radio(key="_learning_page").value == "Simulation"
    assert app.text_input(key="_simulation_libero_instruction").value == wording
    assert len(jobs) == 1
    submitted = jobs[0]
    assert (
        submitted.kind,
        submitted.simulation_task_id,
        submitted.instruction,
        submitted.seed,
        submitted.action_steps,
        submitted.checkpoint_job,
    ) == ("simulation", 1, wording, 17, 50, None)
    app.run()
    assert len(jobs) == 1 and not app.exception


def test_owned_libero_checkpoint_transfers_without_training_again(tmp_path, monkeypatch):
    app, manager, jobs = _app(tmp_path, monkeypatch)
    for index, kind in enumerate(["training", "libero_training"]):
        directory = manager.directory(str(index + 1) * 32)
        directory.mkdir()
        atomic_json(
            directory / "status.json",
            {
                "run_id": directory.name,
                "kind": kind,
                "owner_hash": sha256(b"user").hexdigest(),
                "state": "completed",
                "created_unix": 1,
            },
        )
    atomic_json(
        directory / "result.json",
        {
            "training_sample_instruction": task_spec(0).instruction,
            "initial_loss": 0.8,
            "final_loss": 0.4,
        },
    )
    app.session_state["learning_page"] = "Advanced"
    app.run()
    app.radio(key="_experiment_track").set_value("Train a LIBERO policy").run()
    app.button(key="libero_training_to_sim").click().run()
    assert not app.exception
    assert not jobs and app.selectbox(key="_simulation_libero_policy").value == directory.name
    assert len(app.selectbox(key="_simulation_libero_policy").options) == 2
    app.button(key="start_simulation").click().run()
    assert jobs[0].kind == "simulation" and jobs[0].checkpoint_job == directory.name


def test_switch_back_to_pretrained_across_pages(tmp_path, monkeypatch):
    app, manager, jobs = _app(tmp_path, monkeypatch)
    job = "a" * 32
    directory = manager.directory(job)
    directory.mkdir()
    atomic_json(directory / "status.json", {
        "run_id": job, "kind": "libero_training", "owner_hash": sha256(b"user").hexdigest(),
        "state": "completed", "created_unix": 1,
    })
    app.session_state["learning_page"] = "Intermediate"
    app.run()
    app.radio(key="intermediate_activity").set_value("Run a LIBERO instruction").run()
    key = "_intermediate_libero_policy"
    app.selectbox(key=key).set_value(job).run()
    assert app.session_state["libero_checkpoint"] == job
    app.selectbox(key=key).set_value(MODEL).run()
    app.number_input(key="_intermediate_libero_seed").set_value(3).run()
    assert app.selectbox(key=key).value == MODEL
    assert app.session_state["libero_checkpoint"] is None
    app.button(key="intermediate_libero_run").click().run()
    assert not app.exception
    assert app.selectbox(key="_simulation_libero_policy").value == MODEL
    assert len(jobs) == 1 and jobs[0].checkpoint_job is None


def test_comparison_requires_matching_render_and_model(tmp_path, monkeypatch):
    from vla_visualizer.simulation.compatibility import MODEL, REVISION

    owner = "user"
    manager = JobManager(tmp_path)
    monkeypatch.setattr(workflow, "manager", lambda: manager)
    for i, checkpoint in enumerate([None, "c" * 32]):
        job = str(i + 1) * 32
        directory = manager.directory(job)
        (directory / "frames").mkdir(parents=True)
        (directory / "frames/initial_scene.png").write_bytes(b"matching image")
        atomic_json(
            directory / "config.json",
            {
                "seed": 3,
                "device": "cpu",
                "max_steps": 100,
                "max_seconds": 300,
                "action_steps": 50,
                "simulation_task_id": 1,
                "instruction": "Move the bowl.",
                "checkpoint_job": checkpoint,
            },
        )
        atomic_json(
            directory / "status.json",
            {
                "run_id": job,
                "owner_hash": sha256(owner.encode()).hexdigest(),
                "kind": "simulation",
                "state": "completed",
                "created_unix": i,
            },
        )
        atomic_json(
            directory / "result.json",
            {
                "model": MODEL,
                "revision": REVISION,
                "task_success": bool(i),
                "termination": "step_limit",
            },
        )
    app = AppTest.from_string("""
from vla_visualizer.ui.libero_activity import render_comparison
from vla_visualizer.ui.workflow import manager
from vla_visualizer.execution.jobs import read_json
jobs = manager().completed("user", "simulation")
job = jobs[0]["run_id"]
render_comparison("user", manager(), job, read_json(manager().directory(job) / "result.json"), jobs, False)
""").run()
    assert not app.exception and [m.value for m in app.metric] == ["Not successful", "Success"]
    (directory / "frames/initial_scene.png").write_bytes(b"different initial view")
    app.run()
    assert not app.exception and not app.metric and app.button(key=f"libero_baseline_{job}")


def test_completed_so100_experiment_transfers_only_authored_text(tmp_path, monkeypatch):
    app, manager, jobs = _app(tmp_path, monkeypatch)
    directory = manager.directory("e" * 32)
    directory.mkdir()
    atomic_json(
        directory / "status.json",
        {
            "run_id": directory.name,
            "kind": "experiment",
            "owner_hash": sha256(b"user").hexdigest(),
            "state": "completed",
            "created_unix": 1,
        },
    )
    text = "Place the cube into the blue box."
    atomic_json(
        directory / "config.json",
        {
            "instruction": "Pick up the cube and place it in the box.",
            "comparison_instruction": text,
            "seed": 91,
            "device": "cuda",
        },
    )
    app.session_state["learning_page"] = "Intermediate"
    app.run()
    app.radio(key="intermediate_activity").set_value("Run a LIBERO instruction").run()
    app.selectbox(key="_intermediate_libero_task").set_value(1).run()
    app.button(key="libero_copy_so100").click().run()
    assert not app.exception and not jobs
    assert app.text_input(key="_intermediate_libero_instruction").value == text
    assert app.selectbox(key="_intermediate_libero_task").value == 1
    app.button(key="intermediate_libero_run").click().run()
    assert len(jobs) == 1 and (jobs[0].seed, jobs[0].device, jobs[0].checkpoint_job) == (
        0,
        "cpu",
        None,
    )
    assert (jobs[0].instruction, jobs[0].simulation_task_id) == (text, 1)


def test_real_training_delta_is_submitted_from_advanced(tmp_path, monkeypatch):
    from io import BytesIO
    from time import monotonic, sleep
    import zipfile

    from vla_visualizer.execution.jobs import TERMINAL, read_json

    manager = JobManager(tmp_path)
    monkeypatch.setattr(workflow, "manager", lambda: manager)
    monkeypatch.setattr(simulation_page, "manager", lambda: manager)
    owner = "student"
    app = AppTest.from_file(ROOT / "app.py", default_timeout=45)
    app.session_state["job_owner"] = owner
    app.session_state["learning_page"] = "Advanced"
    app.run()
    app.radio(key="_experiment_track").set_value("Train a LIBERO policy").run()
    app.button(key="train_libero_checkpoint").click().run()
    assert not app.exception
    trained = app.session_state["active_job"]
    deadline = monotonic() + 20
    while monotonic() < deadline:
        status = manager.status(trained, owner)
        if status["state"] in TERMINAL:
            break
        sleep(0.1)
    assert status["state"] == "completed", status
    result = read_json(manager.directory(trained) / "result.json")
    assert result["optimizer_steps"] == 2
    assert result["initial_loss"] > result["final_loss"]
    with zipfile.ZipFile(BytesIO(manager.export(trained, owner))) as archive:
        assert {"status.json", "checkpoint/manifest.json", "checkpoint/delta.safetensors"} <= set(
            archive.namelist()
        )
        assert b"owner_hash" not in archive.read("status.json")
        assert read_json(manager.directory(trained) / "status.json")["run_id"] == trained

    # Submit through the real job manager; the simulator runtime is tested separately.
    monkeypatch.setattr(simulation_page, "worker_readiness", lambda: {"start_blockers": []})
    monkeypatch.setattr("vla_visualizer.execution.jobs.subprocess.Popen", lambda *a, **kw: None)
    app.run()
    app.button(key="libero_training_to_sim").click().run()
    assert not app.exception
    assert app.selectbox(key="_simulation_libero_policy").value == trained
    app.button(key="start_simulation").click().run()
    assert not app.exception
    config = read_json(manager.directory(app.session_state["active_job"]) / "config.json")
    assert config["checkpoint_job"] == trained
    assert config["libero_checkpoint_dir"] == str(manager.directory(trained))
