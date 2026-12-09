"""Prepare a pinned LIBERO run in the configured, supervised worker."""

import os

from scripts.prepare_assets import prepare_assets
from scripts.prepare_models import prepare_models
from scripts.render_probe import (
    probe_renderers,
    probe_task_renderers,
    render_environment,
    renderer_failures,
)
from vla_visualizer.execution.jobs import atomic_json
from vla_visualizer.simulation.compatibility import preflight


def prepare_rollout(directory, device, *, seed=0, progress, check_cancel):
    setup = {"stages": {}}
    phase = "dependencies"
    try:
        progress("Checking simulator worker packages")
        readiness = preflight()
        atomic_json(directory / "preflight.json", readiness)
        if readiness["start_blockers"]:
            raise RuntimeError(" ".join(readiness["start_blockers"]))
        setup["stages"][phase] = {"status": "passed", "versions": readiness["versions"]}

        phase = "rendering"
        progress("Checking headless rendering")
        cpu = device == "cpu"
        render = probe_renderers(
            directory / "render_probe.json",
            cpu=cpu,
            backend=readiness["render_backend"],
            check_cancel=check_cancel,
        )
        if not render["selected_backend"]:
            raise RuntimeError("Headless rendering failed. " + renderer_failures(render))
        setup["stages"][phase] = {"status": "passed", "scope": "MuJoCo primitive only"}

        phase = "assets"
        if readiness["asset_blockers"]:
            progress("Preparing pinned LIBERO task assets")
            prepare_assets(allow_download=True)
        setup["stages"][phase] = {"status": "prepared" if readiness["asset_blockers"] else "cached"}

        phase = "task_reset"
        progress("Testing the LIBERO task reset and both cameras in an isolated process")
        verified = probe_task_renderers(
            directory, render, cpu=cpu, seed=seed, check_cancel=check_cancel
        )
        backend = verified["selected_backend"]
        if not backend:
            raise RuntimeError(
                "LIBERO reset or camera rendering failed. " + renderer_failures(verified)
            )
        os.environ.update(render_environment(backend, cpu=cpu))
        scene = {"latest_scene": "verified_reset/first_scene.png", "simulator_control_step": 0}
        setup["stages"][phase] = {"status": "passed", "backend": backend, "seed": seed, **scene}
        progress("LIBERO reset and both cameras verified", **scene)

        phase = "checkpoint"
        if readiness["model_blockers"]:
            progress("Preparing the pinned policy and tokenizer", **scene)
            prepare_models(
                "simulation", allow_download=True, output=directory / "prepared_models.json"
            )
        setup["stages"][phase] = {"status": "prepared" if readiness["model_blockers"] else "cached"}

        phase = "prerequisites"
        check_cancel()
        report = preflight()
        if report["blockers"]:
            raise RuntimeError(" ".join(report["blockers"]))
        setup["stages"][phase] = {"status": "passed"}
        return backend
    except Exception as exc:
        setup["stages"][phase] = {
            "status": "stopped",
            "error": f"{type(exc).__name__}: {exc}"[:3000],
        }
        raise
    finally:
        atomic_json(directory / "simulation_setup.json", setup)
