import json

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from vla_visualizer.execution.jobs import JobManager
from vla_visualizer.ui.recorded_investigation import evaluate_window


def test_window_boundaries_units_and_strict_threshold():
    a = [[0, 10]] * 4
    b = [[0, 90], [0, 8], [0, 13], [0, 10]]
    measured = evaluate_window(a, b, 1, 2, 3, 2.0)
    assert [row["absolute_difference"] for row in measured["steps"]] == [2, 3]
    assert measured["steps_above"] == 1
    assert measured["steps_examined"] == 2
    assert measured["first_peak_step"] == 3
    assert evaluate_window(a, a, 1, 4, 4, 0)["steps_above"] == 0
    with pytest.raises(ValueError):
        evaluate_window(a, b, 1, 0, 3, 2)


def test_cpu_investigation_recomputes_and_keeps_claim_with_criterion(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("A recorded investigation must not submit a model job.")

    reports = []
    download = st.download_button

    def capture_download(label, data, **kwargs):
        reports.append(json.loads(data))
        return download(label, data, **kwargs)

    monkeypatch.setattr(JobManager, "submit", forbidden)
    monkeypatch.setattr(st, "download_button", capture_download)
    app = AppTest.from_string(
        "from vla_visualizer.ui.recorded_investigation import render_recorded_investigation\n"
        "render_recorded_investigation()",
        default_timeout=30,
    ).run()
    assert not app.exception
    assert len(app.selectbox(key="recorded_output").options) == 6
    assert any("15.767 degrees" in m.value for m in app.markdown)
    app.selectbox(key="recorded_output").set_value("gripper").run()
    assert any("1.025 percentage points" in m.value for m in app.markdown)
    original_claim = app.text_area[1].key
    app.text_area(key=original_claim).set_value(
        "Gripper differences exceed 1 point in this window."
    ).run()
    app.number_input[0].set_value(20.0).run()
    assert any("0 of 50 selected steps" in m.value for m in app.markdown)
    assert app.text_area[1].value == ""
    app.slider[0].set_range(10, 14).run()
    assert any("0 of 5 selected steps" in m.value for m in app.markdown)
    app.slider[0].set_range(1, 50).run()
    app.number_input[0].set_value(1.0).run()
    assert app.text_area(key=original_claim).value.startswith("Gripper differences")
    assert not app.exception
    report = reports[-1]
    assert report["criterion"]["dimension"] == "gripper"
    assert report["criterion"]["threshold"] == 1.0
    assert report["criterion"]["unit"] == "calibrated gripper percentage points"
    assert report["claim"] == app.text_area(key=original_claim).value
    assert report["source"]["baseline_capture_id"] != report["source"]["variation_capture_id"]
    assert len(report["measurements"]["steps"]) == 50 and report["task_success"] is None
