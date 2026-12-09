"""Immutable candidate and fail-closed source/runtime compatibility checks."""

import importlib.metadata as metadata
import importlib.util
import os
from pathlib import Path
import sys

from vla_visualizer.simulation.tasks import active_task, task_spec
from vla_visualizer.config import cache_dir as baseline_cache_dir, model_downloads_enabled, path_setting


def model_cache() -> Path:
    return path_setting("VLA_SIM_MODEL_CACHE", ".cache/libero/hub")


def backbone_cache() -> Path:
    from vla_visualizer.adapters.smolvla_config import BACKBONE, BACKBONE_FILES, BACKBONE_REVISION

    relative = Path("models--" + BACKBONE.replace("/", "--")) / "snapshots" / BACKBONE_REVISION
    baseline = baseline_cache_dir()
    if all((baseline / relative / name).is_file() for name in BACKBONE_FILES):
        return baseline
    return model_cache()


MODEL = "lerobot/smolvla_libero"
REVISION = "a24f1f380461b665158d52acd140152c79e8b36d"
ASSETS_REPO = "lerobot/libero-assets"
ASSETS_REVISION = "0b3ea86be5fe169d0fd036ae63d1070ec09e90f6"
SUITE = "libero_spatial"
TASK_ID = 0
TASK_NAME = task_spec(TASK_ID).name
INSTRUCTION = TASK_NAME.replace("_", " ")
REQUIRED_VERSIONS = {
    "lerobot": "0.6.1",
    "hf-libero": "0.1.4",
    "robosuite": "1.4.0",
    "mujoco": "3.3.7",
}
CAMERA_MAP = (
    ("observation.images.image", "observation.images.camera1"),
    ("observation.images.image2", "observation.images.camera2"),
)
STATE_NAMES = (
    "eef_x",
    "eef_y",
    "eef_z",
    "axis_angle_x",
    "axis_angle_y",
    "axis_angle_z",
    "gripper_left_qpos",
    "gripper_right_qpos",
)
ACTION_NAMES = (
    "delta_x",
    "delta_y",
    "delta_z",
    "delta_axis_angle_x",
    "delta_axis_angle_y",
    "delta_axis_angle_z",
    "gripper",
)


def assets_dir() -> Path:
    return path_setting("VLA_LIBERO_ASSETS", ".cache/libero/assets")


def package_versions() -> dict:
    versions = {}
    for name in REQUIRED_VERSIONS:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def preflight(task_id=None) -> dict:
    task = active_task() if task_id is None else task_spec(task_id)
    from vla_visualizer.adapters.smolvla_config import (
        BACKBONE,
        BACKBONE_FILES,
        BACKBONE_REVISION,
        CHECKPOINT_FILES,
    )

    versions = package_versions()
    package_blockers = [
        f"{name}=={expected} required; installed: {versions[name] or 'not installed'}"
        for name, expected in REQUIRED_VERSIONS.items()
        if versions[name] != expected
    ]
    if versions["mujoco"] and not importlib.util.find_spec("mujoco"):
        package_blockers.append("The worker cannot find the MuJoCo Python module.")
    model_blockers, asset_blockers = [], []
    snapshot = model_cache() / "models--lerobot--smolvla_libero" / "snapshots" / REVISION
    missing = [
        name for name in (*CHECKPOINT_FILES, "train_config.json") if not (snapshot / name).is_file()
    ]
    if missing:
        model_blockers.append("Pinned LIBERO checkpoint files missing: " + ", ".join(missing))
    backbone = (
        backbone_cache()
        / ("models--" + BACKBONE.replace("/", "--"))
        / "snapshots"
        / BACKBONE_REVISION
    )
    if any(not (backbone / name).is_file() for name in BACKBONE_FILES):
        model_blockers.append("Pinned SmolVLM backbone configuration or tokenizer files are missing.")
    manifest_path = assets_dir() / "phase5_asset_manifest.json"
    if not manifest_path.is_file():
        asset_blockers.append("The selected task has no verified minimal asset manifest.")
    else:
        try:
            asset_manifest(check_files=True)
        except (OSError, ValueError) as exc:
            asset_blockers.append(f"Selected task asset manifest: {exc}")
    backend = os.environ.get("MUJOCO_GL")
    configuration_blockers = []
    if backend and backend not in {"egl", "osmesa"}:
        configuration_blockers.append("MUJOCO_GL must be egl, osmesa, or unset for automatic detection.")
    preparation = asset_blockers + model_blockers
    start_blockers = package_blockers + configuration_blockers
    if preparation and not model_downloads_enabled():
        start_blockers += ["Required files are missing and downloads are disabled.", *preparation]
    blockers = package_blockers + configuration_blockers + preparation
    if not backend:
        blockers.append("A headless render backend has yet to be verified for this run.")
    return {
        "status": "blocked" if start_blockers else "preparation_available" if preparation else "prerequisites_present",
        "integration_verified": False,
        "task_success": None,
        "blockers": blockers,
        "start_blockers": start_blockers,
        "package_blockers": package_blockers,
        "asset_blockers": asset_blockers,
        "model_blockers": model_blockers,
        "model": MODEL,
        "revision": REVISION,
        "suite": SUITE,
        "task_id": task.id,
        "task_name": task.name,
        "instruction": task.instruction,
        "versions": versions,
        "python_executable": sys.executable,
        "python_prefix": sys.prefix,
        "render_backend": backend,
        "assets_revision": ASSETS_REVISION,
    }


def asset_manifest(check_files=False) -> dict:
    import json

    directory = assets_dir()
    manifest = json.loads((directory / "phase5_asset_manifest.json").read_text())
    if (
        manifest.get("repo") != ASSETS_REPO
        or manifest.get("revision") != ASSETS_REVISION
        or manifest.get("task_name") != TASK_NAME
        or not isinstance(manifest.get("files"), dict)
        or not 1 <= len(manifest["files"]) <= 2000
    ):
        raise ValueError("Asset repository/revision/file-list validation failed")
    if check_files:
        for name in manifest["files"]:
            path = (directory / name).resolve()
            if not path.is_relative_to(directory) or not path.is_file():
                raise ValueError(f"Missing or invalid asset file: {name}")
    return manifest


def verify_assets() -> dict:
    from vla_visualizer.adapters.smolvla import file_sha256

    manifest = asset_manifest(check_files=True)
    for name, digest in manifest["files"].items():
        if file_sha256(assets_dir() / name) != digest:
            raise ValueError(f"Asset checksum validation failed: {name}")
    return manifest


def worker_readiness(task_id=0) -> dict:
    """Check the exact executable used by the simulation job supervisor."""
    import json
    import subprocess
    from vla_visualizer.config import ROOT, worker_python

    task = task_spec(task_id)
    interpreter = worker_python("simulation")
    command = [
        interpreter,
        "-c",
        "import json; from vla_visualizer.simulation.compatibility import preflight; print(json.dumps(preflight()))",
    ]
    try:
        result = subprocess.run(
            command, cwd=ROOT, capture_output=True, text=True, timeout=10, check=True,
            env={**os.environ, "VLA_LIBERO_TASK_ID": str(task.id)},
        )
        return {
            **json.loads(result.stdout),
            "readiness_scope": "configured simulator worker; no model loaded",
        }
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        detail = (
            exc.stderr.strip()[-1500:]
            if isinstance(exc, subprocess.CalledProcessError)
            else f"{type(exc).__name__}: {exc}"
        )
        blockers = [f"Configured simulation worker readiness check failed: {detail}"]
        return {
            "status": "blocked",
            "integration_verified": False,
            "task_success": None,
            "blockers": blockers,
            "start_blockers": blockers,
            "configured_python": interpreter,
            "model": MODEL,
            "revision": REVISION,
            "suite": SUITE,
            "task_id": task.id,
        }
