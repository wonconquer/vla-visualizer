"""Exercise the real rollout scheduler with controlled policy and simulator boundaries."""

import numpy as np
import torch

from vla_visualizer.execution.jobs import read_json
from vla_visualizer.simulation import environment, policy, rollout, video
from vla_visualizer.simulation.compatibility import CAMERA_MAP


def test_fast_demo_uses_updated_observation_after_fifty_commands(tmp_path, monkeypatch):
    class Environment:
        controller_metadata = {"physics_timestep_seconds": 0.002}
        step_count = 0

        def __init__(self, task_id):
            assert task_id == 1

        def observation(self):
            return {
                "pixels": {
                    camera: np.full((4, 4, 3), self.step_count, np.uint8)
                    for camera in ("image", "image2")
                }
            }

        def reset(self, seed):
            assert seed == 17
            return self.observation(), {}

        def simulator_time(self):
            return self.step_count / 20

        def step(self, action):
            assert action.shape == (7,)
            self.step_count += 1
            return self.observation(), 0, False, False, {"is_success": False}

        def close(self):
            pass

    instruction = "Move the black bowl onto the plate."
    checkpoint = str(tmp_path / "trained")

    class Policy:
        metadata = {}

        def __init__(self, device, seed):
            assert (device, seed) == ("cpu", 17)

        def load(self, checkpoint_directory):
            assert checkpoint_directory == checkpoint

        def prepare(self, observation, submitted_instruction):
            assert submitted_instruction == instruction
            pixels = observation["pixels"]
            step = int(pixels["image"][0, 0, 0])
            return (
                {"observation.state": torch.full((1, 8), step)},
                [step] * 8,
                {original: pixels[original.rsplit(".", 1)[-1]] for original, _ in CAMERA_MAP},
            )

        def predict(self, prepared, state, capture):
            return np.zeros((50, 7)), {"stages": []}, 0

        def action(self, row):
            return row

        def close(self):
            pass

    monkeypatch.setenv("MUJOCO_GL", "osmesa")
    monkeypatch.setattr(rollout, "preflight", lambda task_id: {"versions": {}, "blockers": []})
    monkeypatch.setattr(environment, "LiberoEnvironment", Environment)
    monkeypatch.setattr(policy, "LiberoPolicy", Policy)
    monkeypatch.setattr(video, "encode_rollout", lambda directory, record: None)
    rollout.run_rollout(
        tmp_path,
        {
            "device": "cpu",
            "seed": 17,
            "simulation_task_id": 1,
            "instruction": instruction,
            "libero_checkpoint_dir": checkpoint,
            "action_steps": 50,
            "max_steps": 100,
            "max_seconds": 30,
        },
    )
    record = read_json(tmp_path / "rollout.json")
    assert record["termination"] == "step_limit"
    assert record["control_steps"] == 100
    assert record["policy_source"] == "trained_delta" and record["instruction"] == instruction
    assert [request["observation_control_step"] for request in record["requests"]] == [0, 50]
    for request, start in zip(record["requests"], (0, 50), strict=True):
        assert len(request["policy_input_frames"]) == 2
        assert request["state_before_normalization"] == [start] * 8
        assert request["executed"] == [
            {"action_index": offset, "control_step": start + offset + 1} for offset in range(50)
        ]
