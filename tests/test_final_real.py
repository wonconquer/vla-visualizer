"""Opt-in actual learner experiments, training and fresh-checkpoint inference."""

import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from vla_visualizer.config import ROOT
from vla_visualizer.execution.jobs import JobConfig, JobManager, TERMINAL, read_json
from vla_visualizer.inference.comparison import compare_runs
from vla_visualizer.inference.replay import language_rows


@pytest.mark.integration
@pytest.mark.skipif(
    os.environ.get("ECE525_FINAL_REAL") != "1", reason="Actual pinned CPU policy required"
)
def test_real_learning_training_and_checkpoint():
    out = Path(os.environ.get("ECE525_VALIDATION_DIR", str(ROOT / "outputs/final_20261206/real")))
    out.mkdir(parents=True, exist_ok=True)
    manager = JobManager()
    app = AppTest.from_file(ROOT / "app.py", default_timeout=60).run()
    assert not app.exception
    owner = app.session_state["job_owner"]

    def wait(job):
        deadline = time.monotonic() + 180
        seen = []
        while time.monotonic() < deadline:
            status = manager.status(job, owner)
            seen.append(status["state"])
            if status["state"] in TERMINAL:
                assert status["state"] == "completed", status
                return status, sorted(set(seen))
            time.sleep(0.3)
        manager.cancel(job, owner)
        raise AssertionError("Bounded worker deadline exceeded")

    app.radio(key="_learning_page").set_value("Experiments").run()
    app.radio(key="_experiment_track").set_value("Guided comparison").run()
    app.text_area(key="_notebook_intermediate_hypothesis").set_value(
        "Wording may change tokens and some predicted targets."
    ).run()
    app.button(key="run_intermediate").click().run()
    assert not app.exception
    guided = app.session_state["trial_intermediate"]["job_id"]
    gs, gstates = wait(guided)
    app.run()
    assert not app.exception
    pair = {
        role: read_json(manager.directory(guided) / role / "replay.json")
        for role in ["baseline", "variation"]
    }
    comparison = compare_runs(pair["baseline"], pair["variation"])
    baseline = np.asarray(pair["baseline"]["capture"]["actions"])
    expected = np.asarray(read_json(ROOT / "tests/fixtures/reference_actions.json")["actions"])
    np.testing.assert_allclose(baseline, expected, rtol=0, atol=1e-6)
    count = len(list(manager.root.glob("*/status.json")))
    app.button(key="run_intermediate").click().run()
    assert not app.exception and len(list(manager.root.glob("*/status.json"))) == count
    prepared = ROOT / "assets/education/guided"
    prepared.mkdir(exist_ok=True)
    for role in pair:
        target = prepared / (role + ".json")
        if target.exists():
            previous = read_json(target)
            compare_runs(previous, pair[role])
            np.testing.assert_allclose(
                previous["capture"]["actions"], pair[role]["capture"]["actions"], rtol=0, atol=1e-6
            )
        else:
            shutil.copyfile(manager.directory(guided) / role / "replay.json", target)
    if not (prepared / "manifest.json").exists():
        (prepared / "manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "origin": "Actual matched CPU worker",
                    "job_id": guided,
                    "baseline": "baseline.json",
                    "variation": "variation.json",
                    "comparison": comparison,
                },
                indent=2,
            )
            + "\n"
        )
    app.button(key="open_guided_recording").click().run()
    assert not app.exception
    app.radio(key="_learning_page").set_value("Experiments").run()
    app.radio(key="_experiment_track").set_value("Authored experiment").run()
    authored = "Lift the cube carefully and place it inside the box."
    app.text_area(key="_notebook_advanced_hypothesis").set_value(
        "The authored wording changes language tokens; action differences may be small."
    ).run()
    app.text_input(key="_notebook_advanced_instruction").set_value(authored).run()
    app.button(key="run_advanced").click().run()
    assert not app.exception
    advanced = app.session_state["trial_advanced"]["job_id"]
    ads, astates = wait(advanced)
    app.run()
    assert not app.exception
    result = read_json(manager.directory(advanced) / "result.json")
    variation = read_json(manager.directory(advanced) / "variation/replay.json")
    native = next(
        r
        for r in variation["capture"]["intermediates"]["stages"]
        if r["stage_name"] == "language_tokenization"
    )
    assert native["context"]["task"] == [authored + "\n"]
    embeddings = next(
        r for r in variation["capture"]["intermediates"]["stages"] if r["stage_name"] == "language"
    )
    assert native["outputs"]["token_ids"]["values"] == embeddings["inputs"]["tensor"]["values"]
    for field, value in [
        ("claim", "Some predictions differ for this input."),
        ("evidence", "The per-dimension table and tokenizer rows support the comparison."),
        ("limitation", "No environment action or task-success signal was measured."),
    ]:
        app.text_area(key="_notebook_advanced_" + field).set_value(value).run()
    notebook = app.session_state["notebook_export_advanced"]
    assert notebook["interpretation"]["claim"] and notebook["interpretation"]["limitation"]
    assert notebook["comparison"]["variation_instruction"] == authored
    assert notebook["job_id"] == advanced
    count = len(list(manager.root.glob("*/status.json")))
    app.selectbox(key="comparison_joint_advanced").select("wrist_flex").run()
    app.button(key="inspect_variation_advanced").click().run()
    assert not app.exception
    assert app.session_state["education_run"].read()["manifest"]["instruction"] == authored
    assert len(list(manager.root.glob("*/status.json"))) == count
    # Reconstruction is explicitly a new bounded job, never silently base inference.
    app.radio(key="_learning_page").set_value("Experiments").run()
    app.radio(key="_experiment_track").set_value("Training and checkpoints").run()
    before_training = manager.inventory()
    app.button(key="start_job").click().run()
    assert not app.exception and not app.error
    training = app.session_state["active_job"]
    ts, tstates = wait(training)
    trained = read_json(manager.directory(training) / "result.json")
    assert trained["base_preserved"] and trained["frozen_parameters_preserved"]
    assert all(
        np.isfinite(m["loss"]) and np.isfinite(m["gradient_norm"]) and m["gradient_norm"] > 0
        for m in trained["metrics"]
    )
    assert all(value > 0 for value in trained["parameter_max_abs_update"].values())
    app.run()
    assert not app.exception
    assert app.selectbox(key="checkpoint_selection").value == training
    before_evaluation = manager.inventory()
    app.button(key="evaluate_training").click().run()
    evaluation = app.session_state["active_job"]
    es, estates = wait(evaluation)
    app.run()
    assert not app.exception
    evaluated = read_json(manager.directory(evaluation) / "result.json")
    assert evaluated["metadata"]["post_training_probe_comparison"]["max_absolute_difference"] == 0
    assert (
        app.session_state["education_evaluation"].read()["capture"]["metadata"][
            "parent_training_run_id"
        ]
        == training
    )
    count = len(list(manager.root.glob("*/status.json")))
    app.button(key="evaluate_training").click().run()
    assert not app.exception and len(list(manager.root.glob("*/status.json"))) == count
    assert manager.export(evaluation, owner)
    # Reopen owned completed experiments after an application/session restart.
    fresh = AppTest.from_file(ROOT / "app.py", default_timeout=60)
    fresh.session_state["job_owner"] = owner
    fresh.run()
    fresh.radio(key="_learning_page").set_value("Experiments").run()
    fresh.radio(key="_experiment_track").set_value("Authored experiment").run()
    fresh.selectbox(key="reopen_trial_advanced").select(advanced).run()
    fresh.button(key="reopen_trial_button_advanced").click().run()
    assert not fresh.exception
    assert fresh.session_state["notebook_export_advanced"]["job_id"] == advanced
    summary = {
        "status": "PASS_ACTUAL_CPU_WORKERS_AND_APPTEST",
        "browser_visual_acceptance": False,
        "guided_job": guided,
        "authored_job": advanced,
        "training_job": training,
        "evaluation_job": evaluation,
        "inventory_before_training": before_training,
        "inventory_before_evaluation": before_evaluation,
        "canonical_max_absolute_difference": float(np.abs(baseline - expected).max()),
        "rtol": 0,
        "atol": 1e-6,
        "guided_comparison": comparison,
        "authored_comparison": result["comparison"],
        "authored_instruction": authored,
        "native_tokenizer_task": native["context"]["task"],
        "tokenizer_embedding_ids_equal": True,
        "authored_tokens": language_rows(variation["capture"]),
        "notebook": notebook,
        "replay_added_jobs": 0,
        "repeated_evaluation_added_jobs": 0,
        "owned_reopening": True,
        "training_metrics": trained["metrics"],
        "trainable_parameter_updates": trained["parameter_max_abs_update"],
        "frozen_parameters_preserved": True,
        "base_preserved": True,
        "checkpoint_reload": evaluated["metadata"]["post_training_probe_comparison"],
        "states": {
            "guided": gstates,
            "authored": astates,
            "training": tstates,
            "evaluation": estates,
        },
        "worker_measurements": {
            name: {
                key: status.get(key)
                for key in ["wall_seconds", "peak_group_rss_kib_sampled", "artifact_bytes"]
            }
            for name, status in [
                ("guided", gs),
                ("authored", ads),
                ("training", ts),
                ("evaluation", es),
            ]
        },
    }
    (out / "validation.json").write_text(json.dumps(summary, indent=2) + "\n")


@pytest.mark.integration
@pytest.mark.skipif(
    os.environ.get("ECE525_FINAL_REAL") != "1", reason="Actual bounded worker cancellation"
)
def test_actual_experiment_busy_and_cancelled():
    from vla_visualizer.execution.jobs import acquire_lease

    out = Path(os.environ.get("ECE525_VALIDATION_DIR", str(ROOT / "outputs/final_20261206/real")))
    out.mkdir(parents=True, exist_ok=True)
    manager = JobManager()
    app = AppTest.from_file(ROOT / "app.py", default_timeout=45).run()
    app.radio(key="_learning_page").set_value("Explore a Model").run()
    app.button(key="saved_full_loop").click().run()
    snapshot = app.session_state["education_run"].snapshot
    app.radio(key="_learning_page").set_value("Experiments").run()
    app.radio(key="_experiment_track").set_value("Authored experiment").run()
    app.button(key="run_advanced").click().run()
    assert not app.exception
    job = app.session_state["trial_advanced"]["job_id"]
    owner = app.session_state["job_owner"]
    count = len(list(manager.root.glob("*/status.json")))
    with pytest.raises(RuntimeError, match="Another model job"):
        manager.submit(JobConfig(), owner)
    assert len(list(manager.root.glob("*/status.json"))) == count
    app.button(key="trial_cancel_advanced").click().run()
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        status = manager.status(job, owner)
        if status["state"] in TERMINAL:
            break
        time.sleep(0.2)
    assert status["state"] == "cancelled", status
    acquire_lease(manager.root).close()
    app.run()
    assert not app.exception and app.session_state["education_run"].snapshot == snapshot
    (out / "cancellation.json").write_text(
        json.dumps(
            {
                "status": "PASS_ACTUAL_BUSY_AND_CANCEL",
                "job_id": job,
                "terminal_state": status["state"],
                "lease_released": True,
                "busy_submission_added_jobs": 0,
                "capture_preserved": True,
                "worker_status": status,
                "scope": "Actual UI request/cancel and worker; not browser visual acceptance.",
            },
            indent=2,
        )
        + "\n"
    )
