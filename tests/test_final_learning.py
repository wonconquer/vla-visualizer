"""Learning navigation, authored inputs, matched comparisons and read-only source."""

from copy import deepcopy
import json
from hashlib import sha256

import pytest
from streamlit.testing.v1 import AppTest

from vla_visualizer.config import ROOT
from vla_visualizer.execution.jobs import JobConfig, JobManager, atomic_json
from vla_visualizer.inference.comparison import compare_runs
from vla_visualizer.ui.learning import PAGES, SOURCES, source_excerpt


def measured():
    return json.loads((ROOT / "assets/education/full_loop_replay.json").read_text())


def test_authoring_is_bounded_without_replacing_training_labels():
    text = "Lift the cube carefully and place it inside the box."
    assert JobConfig(instruction=text).instruction == text
    assert (
        JobConfig(
            kind="experiment",
            instruction="Pick up the cube and place it in the box.",
            comparison_instruction=text,
        ).comparison_instruction
        == text
    )
    for invalid in ["", " " + text, text + "\n", "x" * 257, "\x00test"]:
        with pytest.raises(ValueError):
            JobConfig(instruction=invalid)
    with pytest.raises(ValueError):
        JobConfig(kind="training", instruction=text)
    with pytest.raises(ValueError):
        JobConfig(kind="baseline", checkpoint_job="1" * 32)
    with pytest.raises(ValueError):
        JobConfig(kind="experiment", comparison_instruction=text)


def test_matched_comparison_requires_actual_matching_noise_pixels_state_and_task():
    a = measured()
    result = compare_runs(a, a)
    assert all(r["max_absolute_difference"] == 0 for r in result["differences_by_dimension"])
    assert result["task_success"] is None and result["simulator_control_steps"] == 0
    for field in ["seed", "revision", "sample_identity"]:
        b = deepcopy(a)
        b["manifest"][field] = "unmatched"
        with pytest.raises(ValueError, match="Unmatched"):
            compare_runs(a, b)
    b = deepcopy(a)
    b["capture"]["intermediates"]["extended_capture"]["full_loop"][0]["x_before"][0][0][0] += 1
    with pytest.raises(ValueError, match="noise"):
        compare_runs(a, b)
    b = deepcopy(a)
    b["images"][next(iter(b["images"]))]["png_base64"] = "different"
    with pytest.raises(ValueError, match="camera pixels"):
        compare_runs(a, b)
    b = deepcopy(a)
    b["manifest"]["instruction"] = "Displayed text not actually tokenized"
    with pytest.raises(ValueError, match="tokenizer task"):
        compare_runs(a, b)
    b = deepcopy(a)
    b["capture"]["intermediates"].pop("extended_capture")
    with pytest.raises(ValueError, match="Not recorded"):
        compare_runs(a, b)


def test_fresh_learning_route_feedback_persistence_and_no_workers(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Read-only learning interaction submitted a job")

    monkeypatch.setattr(JobManager, "submit", forbidden)
    app = AppTest.from_file(ROOT / "app.py", default_timeout=45).run()
    assert not app.exception
    assert app.radio(key="_learning_page").options == PAGES
    assert any("vision-language-action" in e.value for e in app.markdown)
    app.selectbox(key="study_architecture").select("OpenVLA").run()
    assert not any(widget.key == "education_model" for widget in app.selectbox)
    assert app.radio(key="_learning_page").value == "Overview"
    app.button(key="continue_Beginner").click().run()
    app.radio(key="beginner_goal").set_value("Instruction").run()
    app.radio(key="beginner_outcome").set_value("Simulator step record and updated scene").run()
    app.button(key="beginner_check").click().run()
    assert any("Correct" in e.value for e in app.success)
    assert app.selectbox(key="education_model").options == ["SmolVLA"]
    app.button(key="continue_Intermediate").click().run()
    app.button(key="continue_Advanced").click().run()
    app.text_area(key="_notebook_advanced_hypothesis").set_value(
        "A wording change may change the chunk."
    ).run()
    app.text_input(key="_notebook_advanced_instruction").set_value(
        "Lift the cube carefully and place it inside the box."
    ).run()
    app.radio(key="_learning_page").set_value("Intermediate").run()
    app.radio(key="interpretation_answer").set_value(
        "How predictions change under matched inputs"
    ).run()
    app.button(key="interpretation_check").click().run()
    assert any("Correct" in e.value for e in app.success)
    app.radio(key="_learning_page").set_value("Advanced").run()
    assert (
        app.text_area(key="_notebook_advanced_hypothesis").value
        == "A wording change may change the chunk."
    )
    assert app.text_input(key="_notebook_advanced_instruction").value.startswith("Lift the cube")
    app.button(key="advanced_open_training").click().run()
    assert app.radio(key="_experiment_track").value == "Training and checkpoints"
    app.radio(key="_learning_page").set_value("Beginner").run()
    assert app.session_state["education_run"].read()["capture"]["intermediates"]["extended_capture"]
    app.selectbox(key="_edu_stage").select("wrist_connector").run()
    app.button(key="open_stage_code").click().run()
    assert app.selectbox(key="developer_stage").value == "wrist_connector"
    for stage in SOURCES:
        app.selectbox(key="developer_stage").select(stage).run()
        assert not app.exception, stage
    for item in [*app.code, *app.json, *app.warning, *app.caption]:
        value = str(item.value)
        assert "/data/kohanasol" not in value and "/data/wonheekoh" not in value
    app.button(key="developer_to_explorer").click().run()
    assert app.selectbox(key="_edu_stage").value == "actions"
    assert app.button(key="return_to_lesson")


def test_all_source_excerpts_exist():
    for relative, function, _ in SOURCES.values():
        assert source_excerpt(relative, function)


def test_trial_reruns_and_repeated_clicks_do_not_duplicate_jobs(tmp_path, monkeypatch):
    import vla_visualizer.ui.workflow as workflow

    manager = JobManager(tmp_path)
    monkeypatch.setattr(workflow, "manager", lambda: manager)
    launches = []
    monkeypatch.setattr(
        "vla_visualizer.execution.jobs.subprocess.Popen", lambda *a, **kw: launches.append(a)
    )
    app = AppTest.from_file(ROOT / "app.py", default_timeout=45).run()
    app.radio(key="_learning_page").set_value("Advanced").run()
    text = "Lift the cube carefully and place it inside the box."
    app.text_input(key="_notebook_advanced_instruction").set_value(text).run()
    app.button(key="run_advanced").click().run()
    assert not app.exception
    job = app.session_state["trial_advanced"]["job_id"]
    app.button(key="run_advanced").click().run()
    assert not app.exception and len(launches) == 1
    cfg = json.loads((manager.directory(job) / "config.json").read_text())
    assert (
        cfg["comparison_instruction"] == text
        and cfg["instruction"] == "Pick up the cube and place it in the box."
    )
    app.button(key="trial_cancel_advanced").click().run()
    assert (manager.directory(job) / "cancel").exists()
    assert len(launches) == 1
    from vla_visualizer.execution.jobs import atomic_json, read_json

    for state in ["cancelled", "failed"]:
        current = app.session_state["trial_advanced"]["job_id"]
        path = manager.directory(current) / "status.json"
        atomic_json(path, {**read_json(path), "state": state})
        app.button(key="run_advanced").click().run()
        assert not app.exception
        assert app.session_state["trial_advanced"]["job_id"] != current
    assert len(launches) == 3


def test_simulation_cache_override_preserves_baseline_cache(monkeypatch):
    from vla_visualizer.config import cache_dir
    from vla_visualizer.simulation.compatibility import model_cache

    monkeypatch.setenv("VLA_MODEL_CACHE", "outputs/baseline-test-cache")
    monkeypatch.setenv("VLA_SIM_MODEL_CACHE", "outputs/simulation-test-cache")
    assert cache_dir() == ROOT / "outputs/baseline-test-cache"
    assert model_cache() == ROOT / "outputs/simulation-test-cache"


def test_simulation_recheck_updates_gate_without_submitting(monkeypatch):
    from vla_visualizer.ui import simulation_page

    missing = ["hf-libero==0.1.4 required; installed: not installed"]
    replies = iter([
        {"start_blockers": missing, "package_blockers": missing},
        {"start_blockers": [], "asset_blockers": ["Task files missing"], "model_blockers": ["Policy missing"]},
        {"start_blockers": []},
    ])
    monkeypatch.setattr(simulation_page, "worker_readiness", lambda: next(replies))
    def forbidden(*args, **kwargs):
        raise AssertionError("Readiness must not submit any job")

    monkeypatch.setattr(JobManager, "submit", forbidden)
    app = AppTest.from_file(ROOT / "app.py", default_timeout=30).run()
    app.radio(key="_learning_page").set_value("Simulation").run()
    assert app.button(key="start_simulation").disabled
    assert any("missing required simulator packages" in item.value for item in app.warning)
    assert any("hf-libero==0.1.4" in item.value for item in app.markdown)
    app.button(key="recheck_simulation").click().run()
    assert not app.exception
    assert not app.button(key="start_simulation").disabled
    assert any("first run prepares" in item.value for item in app.info)
    app.button(key="recheck_simulation").click().run()
    assert not app.exception
    assert any("Prerequisites present" in item.value for item in app.success)


def test_previous_comparison_stays_labeled_during_new_request(tmp_path, monkeypatch):
    from vla_visualizer.ui import workflow

    manager = JobManager(tmp_path)
    owner = "experiment-session"
    previous = "a" * 32
    directory = manager.directory(previous)
    recording = ROOT / "assets/education/guided"
    for role in ("baseline", "variation"):
        path = directory / role
        path.mkdir(parents=True)
        (path / "replay.json").write_bytes((recording / f"{role}.json").read_bytes())
    atomic_json(directory / "status.json", {
        "run_id": previous, "kind": "experiment", "state": "completed",
        "owner_hash": sha256(owner.encode()).hexdigest(),
    })
    atomic_json(directory / "config.json", {
        "kind": "experiment",
        "instruction": "Pick up the cube and place it in the box.",
        "comparison_instruction": "Place the cube into the box.",
    })
    monkeypatch.setattr(workflow, "manager", lambda: manager)
    monkeypatch.setattr("vla_visualizer.execution.jobs.subprocess.Popen", lambda *a, **kw: None)
    app = AppTest.from_file(ROOT / "app.py", default_timeout=30)
    app.session_state["job_owner"] = owner
    app.run()
    app.radio(key="_learning_page").set_value("Advanced").run()
    app.button(key="reopen_trial_button_advanced").click().run()
    app.button(key="run_advanced").click().run()
    assert not app.exception
    active = app.session_state["trial_advanced"]["job_id"]
    captions = [item.value for item in app.caption]
    assert active != previous
    assert "Displayed experiment run " + previous in captions
    assert any(active in caption and "starting" in caption for caption in captions)
    assert app.session_state["notebook_export_advanced"]["job_id"] == previous


def test_every_confirmed_member_gets_production_and_demo_roles():
    from scripts.demo_plan import plan

    for count in range(1, 9):
        output = plan(count)
        assert {row["member"] for row in output["segments"]} == set(range(1, count + 1))
        assert all(row["production_role"] and row["demo_role"] for row in output["segments"])
        assert not output["submission_requirements"]["confirmed"]
