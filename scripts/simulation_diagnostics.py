"""Record actual simulator stage diagnostics without treating missing stages as success."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

from scripts.render_probe import probe_renderers, probe_task_renderers, render_environment
from vla_visualizer.config import ROOT
from vla_visualizer.simulation.tasks import active_task, TASKS
from vla_visualizer.simulation.compatibility import (
    REQUIRED_VERSIONS,
    REVISION,
    assets_dir,
    model_cache as cache_dir,
    package_versions,
    preflight,
    verify_assets,
)
from vla_visualizer.execution.jobs import atomic_json, model_lease


def reset_scene(output, seed=0):
    """Run only the genuine environment reset in the selected simulator interpreter."""
    from PIL import Image
    from vla_visualizer.simulation.environment import LiberoEnvironment, scene_rgb, validate_scene

    environment = LiberoEnvironment()
    try:
        observation, _ = environment.reset(seed=seed)
        pixels = observation["pixels"]
        validate_scene(observation)
        path = output / "first_scene.png"
        Image.fromarray(scene_rgb(observation)).save(path)
        atomic_json(
            output / "first_scene.json",
            {
                "suite": "libero_spatial",
                "task_id": active_task().id,
                "seed": seed,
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
    parser.add_argument("--task-id", type=int, choices=tuple(TASKS), default=active_task().id)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=0, help="Seed for the task reset and policy.")
    parser.add_argument(
        "--reset-only",
        action="store_true",
        help="Save the genuine first task frame without loading a policy",
    )
    parser.add_argument("--reset-child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.environ["VLA_LIBERO_TASK_ID"] = str(args.task_id)
    rollout = None
    args.output.mkdir(parents=True, exist_ok=True)
    if args.reset_child:
        with model_lease():
            reset_scene(args.output, args.seed)
        return 0
    if os.environ.get("MUJOCO_GL") not in (None, "osmesa", "egl"):
        parser.error("MUJOCO_GL must be egl, osmesa, or unset.")
    required = REQUIRED_VERSIONS
    versions = package_versions()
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
    render = None
    dependency_env = {**os.environ, "PYTHONFAULTHANDLER": "1"}
    if not args.quick:
        for name in ("first_scene.png", "first_scene.json"):
            (args.output / name).unlink(missing_ok=True)
        render = probe_renderers(
            args.output / "render_probe.json",
            cpu=True,
            backend=os.environ.get("MUJOCO_GL"),
        )
        if render["selected_backend"]:
            dependency_env.update(render_environment(render["selected_backend"], cpu=True))
        stages["D_render"] = {
            "status": "NOT_RUN",
            "reason": "A primitive renderer probe does not verify the task cameras.",
            "backend_probe": str(args.output / "render_probe.json"),
        }
    command = [
        sys.executable,
        "-c",
        'from vla_visualizer.simulation.environment import import_libero; import_libero(); import lerobot.envs.libero; import robosuite; import mujoco; print("imports OK")',
    ]
    try:
        result = subprocess.run(command, env=dependency_env, capture_output=True, timeout=90)
        returncode = result.returncode
        import_log = result.stdout + result.stderr
    except subprocess.TimeoutExpired as exc:
        returncode = None
        import_log = (
            (exc.stdout or b"")
            + (exc.stderr or b"")
            + b"\nDependency import timed out after 90 seconds."
        )
    (args.output / "A_dependency.log").write_bytes(import_log)
    stages["A_dependency"] = {
        "status": "PASS" if returncode == 0 and versions == required else "FAIL",
        "returncode": returncode,
        "versions": versions,
        "required_versions": required,
        "command": command,
        "log": str(args.output / "A_dependency.log"),
    }
    report = preflight()
    manifest = assets_dir() / "phase5_asset_manifest.json"
    assets_verified = False
    asset_error = None
    if manifest.is_file():
        try:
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
        if versions == required and assets_verified and render["selected_backend"]:
            task = probe_task_renderers(args.output, render, cpu=True, seed=args.seed)
            backend = task["selected_backend"]
            stages["C_reset"] = {
                "status": "PASS" if backend else "FAIL",
                "log": str(args.output / "task_render_probe.json"),
            }
            if backend:
                os.environ.update(render_environment(backend, cpu=True))
                report = preflight()
                stages["A_dependency"] = {
                    "status": "PASS",
                    "versions": versions,
                    "scope": "Imports completed in the verified LIBERO reset",
                    "backend": backend,
                    "log": str(args.output / "task_render_probe.json"),
                }
                for name in ("first_scene.png", "first_scene.json"):
                    shutil.copyfile(args.output / "verified_reset" / name, args.output / name)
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
                            "simulation_task_id": args.task_id,
                            "seed": args.seed,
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
        and (args.quick or stages["C_reset"]["status"] == "PASS")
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
