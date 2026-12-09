"""Record actual simulator stage diagnostics without treating missing stages as success."""

import argparse
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

from vla_visualizer.config import ROOT
from vla_visualizer.simulation.compatibility import REQUIRED_VERSIONS, model_cache as cache_dir
from vla_visualizer.execution.jobs import atomic_json, model_lease


def reset_scene(output):
    """Run only the genuine environment reset in the selected simulator interpreter."""
    from PIL import Image
    from vla_visualizer.simulation.environment import LiberoEnvironment, scene_rgb

    environment = LiberoEnvironment()
    try:
        observation, _ = environment.reset(seed=0)
        pixels = observation["pixels"]
        for camera in ("image", "image2"):
            rgb = pixels[camera]
            if rgb.shape != (256, 256, 3) or rgb.dtype.name != "uint8" or rgb.max() == rgb.min():
                raise ValueError(f"Invalid genuine RGB observation from {camera}")
        path = output / "first_scene.png"
        Image.fromarray(scene_rgb(observation)).save(path)
        atomic_json(
            output / "first_scene.json",
            {
                "suite": "libero_spatial",
                "task_id": 0,
                "seed": 0,
                "source": "agentview after official reset and settling",
                "backend": os.environ.get("MUJOCO_GL"),
                "camera_shapes": {name: list(image.shape) for name, image in pixels.items()},
                "controller": environment.controller_metadata,
                "file": path.name,
            },
        )
    finally:
        environment.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "outputs/phase5_integrated/simulation"
    )
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--reset-only",
        action="store_true",
        help="Save the genuine first task frame without loading a policy",
    )
    parser.add_argument("--reset-child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    rollout = None
    args.output.mkdir(parents=True, exist_ok=True)
    if args.reset_child:
        with model_lease():
            reset_scene(args.output)
        return 0
    required = REQUIRED_VERSIONS
    versions = {}
    for name in required:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    stages = {
        key: {"status": "NOT_RUN", "reason": "dependency/asset prerequisites not verified"}
        for key in [
            "A_dependency",
            "B_assets",
            "C_reset",
            "D_render",
            "E_checkpoint",
            "F_observation_normalization",
            "G_inference",
            "H_step",
            "I_repeated_inference",
            "J_cleanup",
            "J_stop",
            "K_cleanup",
        ]
    }
    command = [
        sys.executable,
        "-c",
        'from vla_visualizer.simulation.environment import import_libero; import_libero(); import lerobot.envs.libero; import robosuite; import mujoco; print("imports OK")',
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=20)
    (args.output / "A_dependency.log").write_text(result.stdout + result.stderr)
    stages["A_dependency"] = {
        "status": "PASS" if result.returncode == 0 and versions == required else "FAIL",
        "versions": versions,
        "required_versions": required,
        "command": command,
        "log": str(args.output / "A_dependency.log"),
    }
    from vla_visualizer.simulation.compatibility import preflight, assets_dir, REVISION

    report = preflight()
    manifest = assets_dir() / "phase5_asset_manifest.json"
    assets_verified = False
    asset_error = None
    if manifest.is_file():
        try:
            from vla_visualizer.simulation.compatibility import verify_assets

            verify_assets()
            assets_verified = True
        except (ValueError, OSError, ImportError) as exc:
            asset_error = str(exc)
    stages["B_assets"] = {
        "status": "PASS" if assets_verified else "FAIL",
        "asset_manifest_exists": manifest.is_file(),
        "asset_manifest": str(manifest),
        "hash_verification_error": asset_error,
    }
    snapshot = cache_dir() / "models--lerobot--smolvla_libero" / "snapshots" / REVISION
    stages["E_checkpoint"] = {
        "status": "FAIL" if not (snapshot / "model.safetensors").exists() else "NOT_RUN",
        "weights_present": (snapshot / "model.safetensors").exists(),
        "path": str(snapshot),
        "reason": "immutable checkpoint files unavailable"
        if not snapshot.exists()
        else "requires actual strict load",
    }
    if not args.quick:
        render = subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.render_probe",
                "--output",
                str(args.output / "render_probe.json"),
            ],
            capture_output=True,
            text=True,
            timeout=65,
            cwd=ROOT,
        )
        (args.output / "D_render.log").write_text(render.stdout + render.stderr)
        backend_probe = {
            "status": "PASS" if render.returncode == 0 else "FAIL",
            "command": [sys.executable, "-m", "scripts.render_probe"],
            "log": str(args.output / "render_probe.json"),
        }
        stages["D_render"] = {
            "status": "NOT_RUN",
            "reason": "The backend probe is separate from a genuine initial task scene.",
            "backend_probe": backend_probe,
        }
        if (
            stages["A_dependency"]["status"] == "PASS"
            and assets_verified
            and render.returncode == 0
        ):
            backend = (
                os.environ.get("MUJOCO_GL")
                or json.loads((args.output / "render_probe.json").read_text())["selected_backend"]
            )
            reset = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.simulation_diagnostics",
                    "--reset-child",
                    "--output",
                    str(args.output),
                ],
                env={**os.environ, "MUJOCO_GL": backend, "PYOPENGL_PLATFORM": backend},
                capture_output=True,
                text=True,
                timeout=90,
                cwd=ROOT,
            )
            (args.output / "C_reset.log").write_text(reset.stdout + reset.stderr)
            stages["C_reset"] = {
                "status": "PASS" if reset.returncode == 0 else "FAIL",
                "log": str(args.output / "C_reset.log"),
            }
            if reset.returncode == 0:
                stages["D_render"].update(status="PASS", file=str(args.output / "first_scene.png"))
                stages["D_render"].pop("reason")
        if (
            not args.reset_only
            and not report["blockers"]
            and stages["D_render"]["status"] == "PASS"
        ):
            # Only the existing bounded real worker can establish C/F/G/H/I/J.
            from vla_visualizer.simulation.rollout import run_rollout
            import uuid

            directory = args.output / uuid.uuid4().hex
            directory.mkdir()
            atomic_json(directory / "config.json", {"kind": "simulation"})
            try:
                with model_lease():
                    run_rollout(
                        directory,
                        {
                            "device": "cpu",
                            "seed": 0,
                            "max_steps": 20,
                            "action_steps": 10,
                            "max_seconds": 300,
                        },
                    )
                rollout = json.loads((directory / "rollout.json").read_text())
            except Exception:
                (directory / "traceback.log").write_text(traceback.format_exc())
            journal = directory / "stages.json"
            if journal.exists():
                actual = json.loads(journal.read_text())["stages"]
                aliases = {
                    "C_reset": "C_reset",
                    "D_render": "D_render",
                    "E_checkpoint": "E_policy",
                    "F_observation_normalization": "F_preprocessing",
                    "G_inference": "G_inference",
                    "H_step": "H_action_step",
                    "I_repeated_inference": "I_repeated_inference",
                    "J_stop": "J_stop",
                    "K_cleanup": "K_cleanup",
                    "J_cleanup": "K_cleanup",
                }
                for key, source in aliases.items():
                    stages[key] = {**actual[source], "log": str(journal)}
    ready = (
        all(stages[key]["status"] == "PASS" for key in ("A_dependency", "B_assets"))
        and not report["blockers"]
    )
    output = {
        "schema_version": 2,
        "status": "prerequisites_ready" if ready else "blocked",
        "ready_to_request_rollout": ready,
        "integration_verified": all(v["status"] == "PASS" for v in stages.values()),
        "stages": stages,
        "blockers": report["blockers"],
        "command_environment": {"MUJOCO_GL": os.environ.get("MUJOCO_GL")},
        "task_success": rollout.get("task_success") if rollout else None,
        "simulator_steps": rollout.get("control_steps", 0) if rollout else 0,
        "termination": rollout.get("termination") if rollout else None,
        "scope": "prerequisites only"
        if args.quick
        else "actual staged attempt; backend probe is not the task scene",
    }
    atomic_json(args.output / "stages.json", output)
    print(json.dumps(output, ensure_ascii=False))
    reset_passed = args.reset_only and stages["D_render"]["status"] == "PASS"
    return 0 if output["integration_verified"] or reset_passed or (args.quick and ready) else 2


if __name__ == "__main__":
    raise SystemExit(main())
