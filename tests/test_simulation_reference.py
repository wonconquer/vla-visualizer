from hashlib import sha256

from streamlit.testing.v1 import AppTest

from vla_visualizer.config import ROOT
from vla_visualizer.execution.jobs import read_json
from vla_visualizer.simulation.compatibility import ACTION_NAMES, MODEL, REVISION, SUITE, TASK_ID


def test_bundled_recording_has_real_media_and_step_links():
    directory = ROOT / "assets/education/libero_reference"
    record = read_json(directory / "record.json")
    assert (record["model"], record["revision"], record["suite"], record["task_id"]) == (
        MODEL,
        REVISION,
        SUITE,
        TASK_ID,
    )
    for filename, checksum in record["media_sha256"].items():
        assert sha256((directory / filename).read_bytes()).hexdigest() == checksum
    assert record["frames"][0]["control_step"] == 0 < record["frames"][-1]["control_step"]
    assert record["control_steps"] == len(record["steps"])
    for index, command in enumerate(record["steps"], 1):
        assert command["simulator_control_step"] == index
        assert len(command["applied_action"]) == len(ACTION_NAMES) == 7
        assert command["inference_id"].startswith(record["run_id"] + ":")
        assert command["observation_control_step"] < index


def test_reference_can_be_inspected_without_a_worker(monkeypatch):
    from vla_visualizer.execution.jobs import JobManager

    def forbid(*_args, **_kwargs):
        raise AssertionError("Inspecting a recording started a worker.")

    monkeypatch.setattr(JobManager, "submit", forbid)
    app = AppTest.from_string(
        "from vla_visualizer.ui.simulation_reference import render_reference\nrender_reference()"
    ).run()
    assert not app.exception
    assert app.get("video")
    control = app.select_slider(key="example_libero_step")
    selected = int(control.options[1])
    control.set_value(selected).run()
    assert not app.exception and app.dataframe
    assert int(app.dataframe[0].value.iloc[-1]["Step"]) == selected
