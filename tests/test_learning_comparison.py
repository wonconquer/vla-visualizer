"""Checks the measurements and the notebook in the learner's normal UI flow."""

import json
import shutil

import pyarrow.ipc as ipc
import pytest
from streamlit.testing.v1 import AppTest

from vla_visualizer.config import ROOT
from vla_visualizer.execution.jobs import JobManager, atomic_json, read_json
from vla_visualizer.ui import workflow
from vla_visualizer.ui.learning import GUIDED_INSTRUCTION


def open_page(name):
    app = AppTest.from_file(ROOT / "app.py", default_timeout=30).run()
    app.radio(key="_learning_page").set_value(name).run()
    assert not app.exception
    return app


def test_course_recording_links_selected_joint_step_and_prediction(tmp_path, monkeypatch):
    manager = JobManager(tmp_path)
    monkeypatch.setattr(workflow, "manager", lambda: manager)
    app = open_page("Intermediate")
    key = "recorded_guided"
    app.text_area(key="_notebook_intermediate_hypothesis").set_value("The gripper changes.").run()
    app.selectbox(key="comparison_joint_" + key).select("gripper").run()
    app.slider(key="comparison_step_" + key).set_value(29).run()
    assert not app.exception
    export = app.session_state["notebook_export_" + key]
    recording = ROOT / "assets/education/guided"
    values = [
        read_json(recording / (label + ".json"))["capture"]["actions"][28][5]
        for label in ("baseline", "variation")
    ]
    point = export["selected_measurement"]
    assert point["dimension"] == "gripper" and point["step"] == 29
    assert point["baseline"] == values[0] and point["variation"] == values[1]
    assert point["variation_minus_baseline"] == pytest.approx(values[1] - values[0])
    assert point["difference_unit"] == "percentage points"
    (chart,) = app.get("arrow_vega_lite_chart")
    layers = json.loads(chart.proto.spec)["layer"]
    rule = next(layer for layer in layers if layer.get("data", {}).get("values"))
    assert rule["data"]["values"] == [{"Step": 29}]
    marked = next(layer for layer in layers if layer.get("transform"))
    assert marked["transform"][0]["filter"] == {"field": "Step", "equal": 29}
    table = ipc.open_stream(chart.proto.data.data).read_all().to_pylist()
    assert [row["Target"] for row in table if row["Step"] == 29] == values
    assert export["interpretation"]["hypothesis"] == "The gripper changes."
    assert export["job_id"] == read_json(recording / "manifest.json")["job_id"]
    assert not list(tmp_path.glob("*/status.json"))


def test_authored_notebook_uses_the_prediction_submitted_for_the_displayed_run(
    tmp_path, monkeypatch
):
    manager = JobManager(tmp_path)
    monkeypatch.setattr(workflow, "manager", lambda: manager)
    monkeypatch.setattr("vla_visualizer.execution.jobs.subprocess.Popen", lambda *a, **kw: None)
    app = open_page("Advanced")
    app.text_input(key="_notebook_advanced_instruction").set_value(GUIDED_INSTRUCTION).run()
    app.text_area(key="_notebook_advanced_hypothesis").set_value("Original prediction.").run()
    app.button(key="run_advanced").click().run()
    job = app.session_state["trial_advanced"]["job_id"]
    path = manager.directory(job)
    for role in ("baseline", "variation"):
        (path / role).mkdir()
        shutil.copyfile(
            ROOT / "assets/education/guided" / (role + ".json"), path / role / "replay.json"
        )
    status = path / "status.json"
    atomic_json(status, {**json.loads(status.read_text()), "state": "completed"})
    app.run()
    app.text_area(key="_notebook_advanced_hypothesis").set_value("Future prediction.").run()
    app.text_area(key="_notebook_advanced_claim").set_value("One-run conclusion.").run()
    assert not app.exception
    export = app.session_state["notebook_export_advanced"]
    assert export["job_id"] == job
    assert export["interpretation"]["hypothesis"] == "Original prediction."
    assert export["interpretation"]["claim"] == "One-run conclusion."
