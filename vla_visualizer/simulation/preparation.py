"""Prepare a pinned LIBERO run in the configured, supervised worker."""

from contextlib import contextmanager
import os
from pathlib import Path
import sys
import time

from scripts.prepare_assets import prepare_assets
from scripts.prepare_models import prepare_models
from scripts.render_probe import (
    probe_renderers,
    probe_task_renderers,
    render_environment,
    renderer_failures,
)
from vla_visualizer.execution.jobs import atomic_json, read_json
from vla_visualizer.simulation.compatibility import preflight


def prepare_rollout(directory, device, *, seed=0, progress, check_cancel):
    setup = {"stages": {}}

    @contextmanager
    def stage(name):
        details = setup["stages"][name] = {"status": "running"}
        started = time.monotonic()
        try:
            yield details
            if details["status"] == "running":
                details["status"] = "passed"
        except Exception as exc:
            details.update(status="stopped", error=f"{type(exc).__name__}: {exc}"[:3000])
            raise
        finally:
            details["wall_seconds"] = time.monotonic() - started
            atomic_json(directory / "simulation_setup.json", setup)

    with stage("dependencies") as details:
        progress("Checking simulator worker packages")
        readiness = preflight()
        if not (directory / "initial_preflight.json").exists():
            atomic_json(directory / "initial_preflight.json", readiness)
        atomic_json(directory / "preflight.json", readiness)
        if readiness["start_blockers"]:
            raise RuntimeError(" ".join(readiness["start_blockers"]))
        details["versions"] = readiness["versions"]

    with stage("rendering") as details:
        progress("Checking headless rendering")
        cpu = device == "cpu"
        render = probe_renderers(
            directory / "render_probe.json",
            cpu=cpu,
            backend=readiness["render_backend"],
            check_cancel=check_cancel,
        )
        backend = render["selected_backend"]
        if not backend:
            raise RuntimeError("Headless rendering failed. " + renderer_failures(render))
        details["scope"] = "MuJoCo primitive only"

    with stage("assets") as details:
        if readiness["asset_blockers"]:
            progress("Preparing pinned LIBERO task assets")
            prepare_assets(allow_download=True)
        details["status"] = "prepared" if readiness["asset_blockers"] else "cached"

    scene = {}
    with stage("task_reset") as details:
        compact = cpu and render_environment(backend, cpu=True)["VLA_SIM_CPU_PROFILE"] == "compact"
        if compact and os.environ.get("VLA_SIM_VERIFY_RESET") != "1":
            details.update(
                status="deferred", scope="Both cameras checked on the actual rollout reset"
            )
        else:
            progress("Testing the LIBERO task reset and both cameras in an isolated process")
            verified = probe_task_renderers(
                directory, render, cpu=cpu, seed=seed, check_cancel=check_cancel
            )
            backend = verified["selected_backend"]
            if not backend:
                raise RuntimeError(
                    "LIBERO reset or camera rendering failed. " + renderer_failures(verified)
                )
            scene = {"latest_scene": "verified_reset/first_scene.png", "simulator_control_step": 0}
            details.update(scene)
            progress("LIBERO reset and both cameras verified", **scene)
        details.update(backend=backend, seed=seed)
        os.environ.update(render_environment(backend, cpu=cpu))

    with stage("checkpoint") as details:
        if readiness["model_blockers"]:
            progress("Preparing the pinned policy and tokenizer", **scene)
            prepare_models(
                "simulation", allow_download=True, output=directory / "prepared_models.json",
                defer_policy_checksums=True,
            )
        details["status"] = "prepared" if readiness["model_blockers"] else "cached"

    with stage("prerequisites"):
        check_cancel()
        report = preflight()
        if report["blockers"]:
            raise RuntimeError(" ".join(report["blockers"]))
    return backend


def retry_failed_reset(directory):
    """Replace the worker on an unpinned RGB/reset failure, before it loads a policy."""
    # Native OpenGL bindings cannot be switched safely once imported.
    # exec keeps the same supervised PID, process group, memory and time limits.
    first = directory / "initial_preflight.json"
    reset_attempt = directory / "renderer_retry.json"
    if (
        not first.is_file()
        or not (directory / "rollout.json").is_file()
        or reset_attempt.exists()
        or (directory / "cancel").exists()
    ):
        return
    readiness = read_json(first)
    if readiness.get("render_backend") or os.environ.get("VLA_SIM_CPU_PROFILE") != "compact":
        return
    record = read_json(directory / "rollout.json")
    error = record.get("error", "")
    if (
        record["stages"]["C_reset"]["status"] != "FAIL"
        or record.get("control_steps")
        or record.get("frames")
        or record.get("termination") in {"Cancelled", "MemoryError"}
        or not any(
            word in error.lower()
            for word in ("render", "camera", "rgb", "opengl", "egl", "osmesa", "glfw", "gladloadgl")
        )
    ):
        return
    render = read_json(directory / "render_probe.json")
    alternate = next(
        (
            row["backend"]
            for row in render["results"]
            if row["returncode"] == 0 and row["backend"] != record["render_backend"]
        ),
        None,
    )
    if not alternate:
        return
    for name in ("frames", "captures"):
        if any((directory / name).iterdir()):
            return
    atomic_json(
        reset_attempt,
        {
            "first_backend": record["render_backend"],
            "error": error,
            "retry_backend": alternate,
            "first_setup": read_json(directory / "simulation_setup.json"),
        },
    )
    for name in ("frames", "captures"):
        (directory / name).rmdir()
    print(
        f"LIBERO reset failed on {record['render_backend']}: {error}. Retrying on {alternate}.",
        flush=True,
    )
    argv = [sys.executable, "-m", "vla_visualizer.execution.worker", str(Path(directory).resolve())]
    os.execve(sys.executable, argv, {**os.environ, **render_environment(alternate, cpu=True)})
