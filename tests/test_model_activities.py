"""Exercise the course model selection against the actual bundled lesson recordings."""

import pytest
from streamlit.testing.v1 import AppTest

from vla_visualizer.config import ROOT
from vla_visualizer.data.model_recordings import MODELS
from vla_visualizer.execution.jobs import JobManager
from vla_visualizer.ui import compare_models, learning, workflow


def test_overview_switches_between_two_independent_examples(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Overview must not load a model capture or submit a job")

    monkeypatch.setattr(JobManager, "submit", forbidden)
    monkeypatch.setattr(learning, "_lesson_capture", forbidden)
    monkeypatch.setattr(workflow, "recorded_loop", forbidden)
    opened_cameras = []
    original_open = open

    def track_image_file(file, *args, **kwargs):
        if isinstance(file, str) and file.endswith(("so100_top.png", "so100_wrist.png")):
            opened_cameras.append(file)
        return original_open(file, *args, **kwargs)

    monkeypatch.setattr("builtins.open", track_image_file)
    app = AppTest.from_file(ROOT / "app.py", default_timeout=60).run()
    assert not app.exception
    example = "overview_example"
    assert app.radio(key=example).value == "What does the robot see?"
    assert app.radio(key="overview_camera").value == "Top"
    assert opened_cameras[-1] == str(ROOT / "assets/sample_inputs/so100_top.png")
    top = app.get("imgs")[0].proto.imgs[0]
    assert "overhead" in top.caption
    assert any("Pick up the cube and place it in the box." in e.value for e in app.markdown)
    assert any("received both views" in e.value for e in app.caption)

    app.radio(key="overview_camera").set_value("Wrist").run()
    assert opened_cameras[-1] == str(ROOT / "assets/sample_inputs/so100_wrist.png")
    wrist = app.get("imgs")[0].proto.imgs[0]
    assert "gripper" in wrist.caption and wrist.url != top.url

    app.radio(key=example).set_value("What happened after the instruction?").run()
    assert not any(widget.key == "overview_camera" for widget in app.radio)
    assert [image.proto.imgs[0].caption for image in app.get("imgs")] == [
        "Before policy actions", "After 79 policy-controlled steps",
    ]
    assert any("Simulated Franka Panda" in e.value and "LIBERO Spatial task 0" in e.value for e in app.markdown)
    assert any("black bowl" in e.value for e in app.markdown)
    assert not any("Pick up the cube" in e.value for e in app.markdown)
    assert any("c9deec2b2edd" in e.value and "task success" in e.value for e in app.caption)
    assert any("First predicted command applied" in e.value for e in app.markdown)

    app.radio(key=example).set_value("What does the robot see?").run()
    assert not app.exception
    assert any("SO100 robot arm" in e.value for e in app.markdown)
    assert not any("c9deec2b2edd" in e.value for e in app.caption)


@pytest.mark.parametrize(("model", "label"), [
    ("SmolVLA", "Explore recorded SO100 predictions"),
    ("OpenVLA", "Explore recorded action tokens"),
    ("π₀", "Explore recorded action generation"),
])
def test_overview_links_to_selected_recorded_model(model, label, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Model navigation must not submit a job")

    monkeypatch.setattr(JobManager, "submit", forbidden)
    app = AppTest.from_file(ROOT / "app.py", default_timeout=60).run()
    app.selectbox(key="study_architecture").select(model).run()
    action = app.button(key="overview_open_model")
    assert action.label == label
    action.click().run()
    assert not app.exception
    assert app.radio(key="_learning_page").value == "Intermediate"
    assert app.radio(key="intermediate_activity").value == "Compare VLA models"
    assert app.selectbox(key="compare_models").value == model


def test_beginner_links_to_selected_model_and_only_its_recording(monkeypatch):
    def reject_job(*args, **kwargs):
        raise AssertionError("Learning from recordings must not submit any jobs")

    monkeypatch.setattr(JobManager, "submit", reject_job)
    calls = []
    load = compare_models.load_model_recording

    def tracked(model):
        calls.append(model)
        return load(model)

    monkeypatch.setattr(compare_models, "load_model_recording", tracked)
    app = AppTest.from_file(ROOT / "app.py", default_timeout=60).run()
    assert not app.exception
    assert not calls
    app.button(key="continue_Beginner").click().run()
    assert len(app.get("imgs")) >= 2
    assert any(e.value == "Inside SmolVLA" for e in app.header)
    app.selectbox(key="lesson_object").select("Red cube").run()
    app.selectbox(key="lesson_destination").select("In the box").run()
    app.button(key="lesson_target_check").click().run()
    assert any("cube and box" in entry.value for entry in app.success)
    app.selectbox(key="beginner_model_comparison").select("OpenVLA").run()
    assert not calls
    app.button(key="beginner_open_comparison").click().run()
    assert app.radio(key="intermediate_activity").value == "Compare VLA models"
    assert app.selectbox(key="compare_models").value == "OpenVLA"
    assert calls == ["OpenVLA"]
    if load("OpenVLA") is None:
        assert any("verified offline GPU capture" in entry.value for entry in app.info)
        app.button(key="compare_models_source").click().run()
        assert app.selectbox(key="model_source_selection").value == "OpenVLA"
        assert any(MODELS["OpenVLA"][1][1] in entry.value for entry in app.markdown)
        app.checkbox(key="read_offline_capture_source").set_value(True).run()
        assert not app.exception and any("model.predict_action" in entry.value for entry in app.code)
    app.radio(key="_learning_page").set_value("Intermediate").run()
    app.radio(key="intermediate_activity").set_value("Compare VLA models").run()
    app.selectbox(key="compare_models").select("π₀").run()
    assert calls[-1] == "π₀"
    assert not app.exception

    app.selectbox(key="compare_models").select("SmolVLA").run()
    assert not any("Explore a recorded comparison" in entry.value for entry in app.subheader)
    app.toggle(key="compare_models_reveal").set_value(True).run()
    assert not app.exception
    assert any("Explore a recorded comparison" in entry.value for entry in app.subheader)
    assert any("Matched camera pixels" in entry.value for entry in app.markdown)
    assert all(model != "SmolVLA" for model in calls)


def test_replanning_activity_reports_worker_blocker_without_launching(monkeypatch):
    calls = []
    monkeypatch.setattr(
        compare_models, "worker_readiness",
        lambda task: calls.append(task) or {"start_blockers": ["MuJoCo is unavailable."]},
    )
    app = AppTest.from_file(ROOT / "app.py", default_timeout=45).run()
    app.radio(key="_learning_page").set_value("Advanced").run()
    app.radio(key="_experiment_track").set_value("Test replanning frequency").run()
    assert not app.exception and calls == [0]
    for interval in (10, 50):
        button = next(button for button in app.button if button.label == f"Run with {interval} actions per plan")
        assert button.disabled
    assert any("MuJoCo is unavailable" in entry.value for entry in app.warning)
    assert "simulation_pending" not in app.session_state


@pytest.mark.parametrize("model", ["OpenVLA", "π₀"])
def test_reveal_actual_bundled_model_recording(model, monkeypatch):
    if compare_models.load_model_recording(model) is None:
        pytest.skip(f"No GPU recording is bundled for {model}")

    def reject_job(*args, **kwargs):
        raise AssertionError("Recorded output replay must not submit a model job")

    monkeypatch.setattr(JobManager, "submit", reject_job)
    app = AppTest.from_file(ROOT / "app.py", default_timeout=60).run()
    app.radio(key="_learning_page").set_value("Intermediate").run()
    app.radio(key="intermediate_activity").set_value("Compare VLA models").run()
    app.selectbox(key="compare_models").select(model).run()
    app.toggle(key="compare_models_record_" + model).set_value(True).run()
    assert not app.exception and any("Recorded inference" in caption.value for caption in app.caption)
    if model == "OpenVLA":
        app.select_slider(key="compare_models_token").set_value(7).run()
        assert list(app.table[0].value.columns) == ["Instruction", "Token ID", "Decoded control"]
    else:
        app.slider(key="compare_models_flow").set_value(9).run()
        app.slider(key="compare_models_future").set_value(49).run()
        assert list(app.table[0].value.columns) == ["Instruction", "Internal sample", "Velocity estimate", "Final control"]
    assert not app.exception
