"""Rebuild the small frozen training example from the pinned LIBERO demonstration.

Use the simulator environment with the model and backbone cache available.
Run: python -m scripts.build_libero_training_fixture
"""

import json
import os

import numpy as np
from safetensors.numpy import save_file

from vla_visualizer.simulation.compatibility import CAMERA_MAP, MODEL, REVISION
from vla_visualizer.simulation.training import FIXTURE, digest


def main():
    import torch
    from vla_visualizer.simulation.policy import LiberoPolicy

    # Match the mixed BF16/FP32 base used for live CPU rollouts.
    os.environ["VLA_SIM_CPU_PROFILE"] = "compact"
    demonstration = json.loads((FIXTURE / "demo.json").read_text())
    sample = FIXTURE / "demo.npz"
    if digest(sample) != demonstration["decoded_data_sha256"]:
        raise ValueError("The downloaded demonstration differs from its pinned checksum.")
    wrapper = LiberoPolicy(device="cpu", seed=0)
    wrapper.load()
    with np.load(sample, allow_pickle=False) as observation:
        batch = {
            "observation.state": torch.from_numpy(observation["state"]).unsqueeze(0),
            "action": torch.from_numpy(observation["actions"]).unsqueeze(0),
            "task": [demonstration["instruction"]],
        }
        # Dataset frames already use the observation coordinate system of training.
        for index, (raw_key, _) in enumerate(CAMERA_MAP, 1):
            pixels = torch.from_numpy(observation[f"camera{index}"])
            batch[raw_key] = pixels.permute(2, 0, 1).unsqueeze(0).float().div_(255)
    prepared = wrapper.pre(batch)
    if prepared["action"].shape != (1, 50, 7):
        raise ValueError("The demonstration must have 50 unpadded LIBERO action targets.")
    policy = wrapper.policy
    noise = torch.randn(
        1,
        policy.config.chunk_size,
        policy.config.max_action_dim,
        generator=torch.Generator().manual_seed(0),
    )
    time = torch.tensor([0.5])
    target = noise[0, :, :7] - prepared["action"][0]
    tensors = {"target_velocity": target.cpu().numpy().copy()}

    def capture(module, args, output):
        tensors["hidden"] = args[0][0].detach().float().cpu().numpy().copy()
        tensors["base_prediction"] = output[0, :, :7].detach().float().cpu().numpy().copy()

    head = policy.model.action_out_proj
    handle = head.register_forward_hook(capture)
    try:
        with torch.inference_mode():
            native_loss = policy.forward(dict(prepared), noise=noise, time=time)[0].item()
    finally:
        handle.remove()
    fixture_loss = np.mean((tensors["base_prediction"] - target.cpu().numpy()) ** 2)
    np.testing.assert_allclose(fixture_loss, native_loss, rtol=1e-5, atol=1e-7)
    if tensors["hidden"].shape != (50, 720) or not np.isfinite(fixture_loss):
        raise ValueError("The captured expert output has an invalid shape or loss.")
    path = FIXTURE / "features.safetensors"
    save_file(tensors, str(path))
    source = {
        "model": MODEL,
        "base_revision": REVISION,
        "base_artifact_sha256": wrapper.metadata["artifact_sha256"],
        "weight_precision": wrapper.metadata["weight_precision"],
        "feature_sha256": digest(path),
        "demonstration": demonstration,
        "native_loss": native_loss,
        "noise_seed": 0,
        "flow_time": time.item(),
        "target": "Seeded Gaussian noise minus normalized recorded LIBERO actions",
        "hidden": "Input to action_out_proj in the native SmolVLAPolicy.forward on the demonstration",
    }
    (FIXTURE / "source.json").write_text(json.dumps(source, indent=2) + "\n")
    print(f"Verified native LIBERO flow loss {native_loss:.8f}; saved {path.name}")


if __name__ == "__main__":
    main()
