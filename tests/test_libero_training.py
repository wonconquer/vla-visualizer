"""Check the small worker and its checkpoint against the native LIBERO objective."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest
from safetensors.numpy import load_file

from vla_visualizer.simulation.training import FIXTURE, apply_checkpoint, train


def test_low_memory_worker_fits_native_expert_sample(tmp_path):
    # Exercise the real worker in a clean interpreter. Fitting these fixed
    # features should never import the policy, simulation or renderer.
    code = """
import json, sys
from pathlib import Path
from vla_visualizer.execution.worker import main
directory = Path(sys.argv[1])
(directory / "config.json").write_text(json.dumps({
    "kind":"libero_training", "training_steps":3, "batch_size":1, "device":"cpu"}))
assert main(directory) == 0
assert not {"torch", "transformers", "mujoco", "lerobot"}.intersection(sys.modules)
"""
    subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)],
        check=True,
        env={**os.environ, "OPENBLAS_NUM_THREADS": "1"},
    )
    source = json.loads((FIXTURE / "source.json").read_text())
    result = json.loads((tmp_path / "result.json").read_text())
    assert result["initial_loss"] == pytest.approx(source["native_loss"], rel=1e-5)
    assert result["initial_loss"] > result["final_loss"] > 0
    assert result["optimizer_steps"] == 3
    assert result["trainable_parameter_count"] == 5047
    demo = result["demonstration"]
    assert demo["suite_task_id"] == 0
    assert (demo["episode_index"], demo["action_frame_indices"]) == (1401, [0, 49])
    assert demo["dataset_revision"] == "a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4"


def test_delta_roundtrip_changes_only_physical_action_rows(tmp_path):
    import torch

    train(tmp_path, dict(training_steps=2, batch_size=1, device="cpu"))
    source = json.loads((FIXTURE / "source.json").read_text())
    base_metadata = {"artifact_sha256": source["base_artifact_sha256"]}
    with pytest.raises(ValueError, match="incompatible"):
        apply_checkpoint(None, tmp_path, {"artifact_sha256": {"model.safetensors": "different"}})
    updates = load_file(str(tmp_path / "checkpoint" / "delta.safetensors"))
    head = torch.nn.Linear(720, 32)
    old = head.weight.detach()
    old_bias = head.bias.detach()
    identity = apply_checkpoint(head, tmp_path, base_metadata)
    assert identity["training_run_id"] == tmp_path.name
    assert not head.weight.requires_grad
    np.testing.assert_allclose(head.weight[:7] - old[:7], updates["weight_delta"], atol=3e-9)
    np.testing.assert_allclose(head.bias[:7] - old_bias[:7], updates["bias_delta"], atol=3e-9)
    assert torch.equal(head.weight[7:], old[7:])
    assert torch.equal(head.bias[7:], old_bias[7:])
    delta_path = tmp_path / "checkpoint" / "delta.safetensors"
    delta_path.write_bytes(delta_path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="checksum"):
        apply_checkpoint(head, tmp_path, base_metadata)
