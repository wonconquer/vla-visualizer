"""Check CLI behavior and course artifact admission without running GPU policies."""

import json

import pytest

from scripts import capture_compare_models as capture
from vla_visualizer.data.model_recordings import (
    COURSE_INSTRUCTIONS, INPUT_IDENTITY, INPUT_SHA256, OPENVLA, load_model_recording, validate_recording,
)


def test_custom_instruction_stays_private(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(capture, "LOCAL_RESULTS", tmp_path / "private")
    base = ["openvla", "--device", "cuda:1", "--cache", str(tmp_path / "cache")]
    instructions = ["--instruction", "Lift the bowl.", "--instruction", "Set it on the plate."]
    _, args = capture.parse_args(base + instructions + ["--output", str(tmp_path / "private/run")])
    assert args.instruction == ["Lift the bowl.", "Set it on the plate."]
    assert args.device == "cuda:1"
    with pytest.raises(SystemExit, match="2"):
        capture.parse_args(base + instructions + ["--output", str(capture.COURSE_RECORDINGS / "openvla")])
    assert "outputs/local-model-inference" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="2"):
        capture.parse_args(base + ["--instruction", "bad\ninput", "--output", str(tmp_path / "private/run")])
    assert "single-line instruction" in capsys.readouterr().err


def test_course_loader_rejects_local_and_wrong_instruction_pair(tmp_path):
    """Scope validation uses test data only. These values are never bundled."""
    (tmp_path / "agentview.png").write_bytes(b"PNG placeholder for scope validation")
    source = dict(zip(("dataset", "dataset_revision", "episode_index", "frame_index"), INPUT_IDENTITY, strict=True))
    source["decoded_data_sha256"] = INPUT_SHA256
    case = {"instruction": "Lift the bowl.", "actions": [0] * 7, "generated_tokens": [1] * 7,
            "prompt": "Test", "prompt_ids": [1]}
    record = {
        "schema_version": 1, "purpose": "local", "model": "openvla",
        "checkpoint": OPENVLA[0], "revision": OPENVLA[1], "seed": 0, "input_source": source,
        "inputs": {"images": {"agentview": "agentview.png"}}, "cases": [case],
    }
    path = tmp_path / "record.json"
    path.write_text(json.dumps(record))
    assert validate_recording("OpenVLA", tmp_path, purpose="local") == record
    with pytest.raises(ValueError, match="different use"):
        load_model_recording("OpenVLA", tmp_path)
    record["purpose"] = "course"
    record["cases"].append({**case, "instruction": COURSE_INSTRUCTIONS[1]})
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="fixed instruction pair"):
        load_model_recording("OpenVLA", tmp_path)
    record["cases"][0]["instruction"] = COURSE_INSTRUCTIONS[0]
    path.write_text(json.dumps(record))
    assert load_model_recording("OpenVLA", tmp_path) == (tmp_path, record)
