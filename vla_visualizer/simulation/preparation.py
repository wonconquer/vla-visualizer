"""Prepare a pinned LIBERO run in the configured, supervised worker."""

import os

from scripts.prepare_assets import prepare_assets
from scripts.prepare_models import prepare_models
from scripts.render_probe import probe_renderers, render_environment
from vla_visualizer.execution.jobs import atomic_json
from vla_visualizer.simulation.compatibility import preflight


def prepare_rollout(directory, device, *, progress, check_cancel):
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
            directory / "render_probe.json", cpu=cpu,
            backend=readiness["render_backend"], check_cancel=check_cancel,
        )
        backend = render["selected_backend"]
        if not backend:
            details = []
            for entry in render["results"]:
                lines = entry.get("stderr", "").strip().splitlines()
                reason = entry.get("error") or (lines[-1] if lines else "No RGB frame")
                details.append(f"{entry['backend']}: {reason}")
            raise RuntimeError("Headless rendering failed. " + " | ".join(details))
        os.environ.update(render_environment(backend, cpu=cpu))
        setup["stages"][phase] = {"status": "passed", "backend": backend}

        phase = "imports"
        progress("Importing LIBERO and LeRobot")
        from vla_visualizer.simulation.environment import import_libero

        import_libero()
        from lerobot.envs.libero import LiberoEnv

        setup["stages"][phase] = {"status": "passed", "environment": LiberoEnv.__module__}

        phase = "assets"
        if readiness["asset_blockers"]:
            progress("Preparing pinned LIBERO task assets")
            prepare_assets(allow_download=True)
        setup["stages"][phase] = {"status": "prepared" if readiness["asset_blockers"] else "cached"}

        phase = "checkpoint"
        if readiness["model_blockers"]:
            progress("Preparing the pinned policy and tokenizer")
            prepare_models("simulation", allow_download=True, output=directory / "prepared_models.json")
        setup["stages"][phase] = {"status": "prepared" if readiness["model_blockers"] else "cached"}

        phase = "prerequisites"
        check_cancel()
        report = preflight()
        if report["blockers"]:
            raise RuntimeError(" ".join(report["blockers"]))
        setup["stages"][phase] = {"status": "passed"}
        return backend
    except Exception as exc:
        setup["stages"][phase] = {"status": "stopped", "error": f"{type(exc).__name__}: {exc}"[:3000]}
        raise
    finally:
        atomic_json(directory / "simulation_setup.json", setup)
