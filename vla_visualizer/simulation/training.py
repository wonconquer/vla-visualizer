"""Fit the LIBERO velocity projection using one verified frozen training example."""

import hashlib
import json
from pathlib import Path

from vla_visualizer.config import ROOT
from vla_visualizer.execution.jobs import atomic_json
from vla_visualizer.simulation.compatibility import MODEL, REVISION

FIXTURE = ROOT / "assets" / "training" / "libero_projection"
CHECKPOINT_KIND = "libero_flow_projection_delta_v1"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture_manifest():
    manifest = json.loads((FIXTURE / "source.json").read_text())
    if (manifest["model"], manifest["base_revision"]) != (MODEL, REVISION):
        raise ValueError("The LIBERO fixture uses a different base checkpoint.")
    return manifest


def train(directory: Path, config: dict):
    """The equation for full-batch SGD on a linear projection is evaluated in float32."""
    import numpy as np
    from safetensors.numpy import load_file, save_file
    from vla_visualizer.execution.worker import check_cancel, progress

    count = config["training_steps"]
    if not 1 <= count <= 3 or config["batch_size"] != 1 or config["device"] != "cpu":
        raise ValueError("Select 1–3 CPU steps on the fixed LIBERO sample (batch size 1).")
    progress(directory, "Loading the frozen LIBERO demonstration features")
    manifest = _fixture_manifest()
    fixture = FIXTURE / "features.safetensors"
    if digest(fixture) != manifest["feature_sha256"]:
        raise ValueError("The LIBERO training fixture checksum differs from its manifest.")
    sample = load_file(str(fixture))
    hidden, target, baseline = (sample[k] for k in ("hidden", "target_velocity", "base_prediction"))
    if (
        hidden.shape != (50, 720)
        or target.shape != (50, 7)
        or baseline.shape != target.shape
        or any(
            x.dtype != np.float32 or not np.isfinite(x).all() for x in (hidden, target, baseline)
        )
    ):
        raise ValueError("The LIBERO training tensors have an incompatible shape or dtype.")

    # Only the seven physical action coordinates contribute to the native masked loss.
    weights = np.zeros((7, 720), dtype=np.float32)
    bias = np.zeros(7, dtype=np.float32)
    error = baseline - target
    losses = [float(np.mean(error**2))]
    learning_rate = 1e-3
    for step in range(1, count + 1):
        progress(directory, "Training the LIBERO output projection", optimizer_step=step)
        grad = error * (2.0 / error.size)
        weights -= learning_rate * (grad.T @ hidden)
        bias -= learning_rate * grad.sum(axis=0)
        error = baseline + hidden @ weights.T + bias - target
        losses.append(float(np.mean(error**2)))
    if not np.isfinite(losses).all() or not np.isfinite(weights).all():
        raise ValueError("Non-finite LIBERO training result.")
    check_cancel(directory)
    source = manifest["demonstration"]
    # The supervisor also removes this staging directory after an interrupted job.
    checkpoint = directory / ".checkpoint.staging"
    checkpoint.mkdir()
    path = checkpoint / "delta.safetensors"
    save_file({"weight_delta": weights, "bias_delta": bias}, str(path))
    identity = {
        "kind": CHECKPOINT_KIND,
        "base_model": MODEL,
        "base_revision": REVISION,
        "base_artifact_sha256": manifest["base_artifact_sha256"],
        "fixture_sha256": manifest["feature_sha256"],
        "weight_sha256": digest(path),
        "training_run_id": directory.name,
    }
    atomic_json(checkpoint / "manifest.json", identity)
    checkpoint.rename(directory / "checkpoint")
    atomic_json(
        directory / "result.json",
        {
            "training_run_id": directory.name,
            "base_model": MODEL,
            "base_revision": REVISION,
            "initial_loss": losses[0],
            "final_loss": losses[-1],
            "losses": losses,
            "optimizer": "SGD",
            "learning_rate": learning_rate,
            "optimizer_steps": count,
            "trainable_parameter_count": 7 * (720 + 1),
            "batch_size": 1,
            "training_sample_instruction": source["instruction"],
            "demonstration": source,
            "checkpoint": identity,
            "objective": "Mean squared flow velocity error on seven LIBERO action coordinates",
            "scope": "One fixed demonstration, 50 controls, one diffusion time and noise draw. "
            "Test the checkpoint in a separate live rollout to measure task success.",
        },
    )


def apply_checkpoint(head, job: Path, base_metadata):
    """Modify only the active output rows of this run's head on a validated LIBERO base."""
    import numpy as np
    import torch
    from safetensors.numpy import load_file

    manifest = _fixture_manifest()
    directory = job / "checkpoint"
    path = directory / "delta.safetensors"
    state = json.loads((directory / "manifest.json").read_text())
    expected = {
        "kind": CHECKPOINT_KIND,
        "base_model": MODEL,
        "base_revision": REVISION,
        "training_run_id": job.name,
        "fixture_sha256": manifest["feature_sha256"],
        "base_artifact_sha256": base_metadata["artifact_sha256"],
    }
    if (
        any(state.get(k) != v for k, v in expected.items())
        or state["base_artifact_sha256"] != manifest["base_artifact_sha256"]
        or path.stat().st_size > 32 * 1024
        or digest(path) != state["weight_sha256"]
    ):
        raise ValueError("The LIBERO checkpoint identity or checksum is incompatible.")
    updates = load_file(str(path))
    if set(updates) != {"weight_delta", "bias_delta"}:
        raise ValueError("The LIBERO delta contains unexpected tensors.")
    for tensor, shape in ((updates["weight_delta"], (7, 720)), (updates["bias_delta"], (7,))):
        if tensor.shape != shape or tensor.dtype != np.float32 or not np.isfinite(tensor).all():
            raise ValueError("The LIBERO delta has invalid values or dimensions.")
    if tuple(head.weight.shape) != (32, 720) or tuple(head.bias.shape) != (32,):
        raise ValueError("The loaded action projection has an incompatible shape.")
    with torch.no_grad():
        # Detach from file-backed storage; never write through the immutable base mapping.
        for name in ("weight", "bias"):
            original = getattr(head, name)
            updated = original.detach().clone()
            updated[:7].add_(torch.from_numpy(updates[name + "_delta"]).to(updated))
            setattr(head, name, torch.nn.Parameter(updated, requires_grad=False))
    return {
        k: state[k]
        for k in ("kind", "base_model", "base_revision", "training_run_id", "weight_sha256")
    }
