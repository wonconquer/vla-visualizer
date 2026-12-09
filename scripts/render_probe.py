"""Probe headless graphics in isolated processes before importing native libraries."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory

from vla_visualizer.config import ROOT
from vla_visualizer.simulation.tasks import active_task
from vla_visualizer.execution.jobs import atomic_json

CODE = """
import json
import mujoco
import numpy as np
from OpenGL import GL
model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><light pos="0 0 3"/><geom type="sphere" size=".1" rgba="1 0 0 1"/></worldbody></mujoco>')
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
with mujoco.Renderer(model, height=64, width=64) as renderer:
    renderer.update_scene(data)
    frame = renderer.render()
    assert frame.shape == (64,64,3) and frame.dtype == np.uint8 and frame.max() > frame.min()
    renderer_name = GL.glGetString(GL.GL_RENDERER).decode(errors="replace")
print(json.dumps({'rendered':True,'shape':list(frame.shape),'mujoco':mujoco.__version__,'renderer':renderer_name}))
"""


def render_environment(backend, *, cpu):
    env = {"MUJOCO_GL": backend, "PYOPENGL_PLATFORM": backend}
    if cpu:
        env["LIBGL_ALWAYS_SOFTWARE"] = "1"
        env["VLA_SIM_CPU_PROFILE"] = os.environ.get("VLA_SIM_CPU_PROFILE", "compact")
        if env["VLA_SIM_CPU_PROFILE"] == "compact":
            env["LP_NUM_THREADS"] = "1"
        # robosuite's first controller reset can crash in LLVM's JIT optimizer
        # with Mesa software rendering. Use the same controller functions without JIT.
        env["NUMBA_DISABLE_JIT"] = "1"
    else:
        env["VLA_SIM_CPU_PROFILE"] = "reference"
    return env


def _run_candidate(command, backend, *, cpu, timeout, check_cancel):
    check_cancel()
    env = {**os.environ, **render_environment(backend, cpu=cpu), "PYTHONFAULTHANDLER": "1"}
    # The child stays in its worker's process group, so the supervisor deadline also owns it.
    try:
        result = subprocess.run(
            command,
            env=env,
            cwd=ROOT,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:

        def captured(value):
            return value.decode(errors="replace") if isinstance(value, bytes) else value or ""

        record = {
            "backend": backend,
            "returncode": None,
            "signal": None,
            "error": f"Child exceeded the {timeout}-second limit",
            "stdout": captured(exc.stdout),
            "stderr": captured(exc.stderr),
        }
    else:
        code = result.returncode
        record = {
            "backend": backend,
            "returncode": code,
            "signal": signal.Signals(-code).name if code < 0 else None,
            "stdout": result.stdout,
            "stderr": result.stderr,
        }
    check_cancel()
    return record


def probe_renderers(output, *, cpu=False, backend=None, check_cancel=lambda: None):
    backends = (backend,) if backend else ("osmesa", "egl") if cpu else ("egl", "osmesa")
    records = []
    for candidate in backends:
        records.append(
            _run_candidate(
                [sys.executable, "-c", CODE],
                candidate,
                cpu=cpu,
                timeout=30,
                check_cancel=check_cancel,
            )
        )
    selected = next((entry["backend"] for entry in records if entry["returncode"] == 0), None)
    report = {
        "selected_backend": selected,
        "results": records,
        "python_executable": sys.executable,
        "software_rendering_requested": cpu,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output, report)
    return report


def probe_task_renderers(directory, render, *, cpu, seed, check_cancel=lambda: None):
    """Accept only a full LIBERO reset with both cameras and clean subprocess exit."""
    destination = directory / "verified_reset"
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("first_scene.json", "first_scene.png"):
        (destination / name).unlink(missing_ok=True)
    output = directory / "task_render_probe.json"
    report = {"task_id": active_task().id, "seed": seed, "selected_backend": None, "results": []}
    atomic_json(output, report)
    for candidate in render["results"]:
        if candidate["returncode"] != 0:
            continue
        backend = candidate["backend"]
        with TemporaryDirectory(prefix="reset-" + backend + "-", dir=directory) as staging:
            stage = Path(staging)
            command = [
                sys.executable,
                "-m",
                "scripts.simulation_diagnostics",
                "--reset-child",
                "--seed",
                str(seed),
                "--output",
                str(stage.resolve()),
            ]
            result = _run_candidate(
                command, backend, cpu=cpu, timeout=90, check_cancel=check_cancel
            )
            report["results"].append(result)
            if result["returncode"] == 0:
                try:
                    scene = json.loads((stage / "first_scene.json").read_text())
                    if (
                        scene["seed"] != seed
                        or scene.get("task_id", 0) != report["task_id"]
                        or scene["backend"] != backend
                        or any(
                            scene["camera_shapes"][cam] != [256, 256, 3]
                            for cam in ("image", "image2")
                        )
                        or not (stage / "first_scene.png").stat().st_size
                    ):
                        raise ValueError("Reset evidence does not match this attempt")
                except (OSError, KeyError, ValueError) as exc:
                    result["error"] = str(exc)
                else:
                    (stage / "first_scene.png").replace(destination / "first_scene.png")
                    (stage / "first_scene.json").replace(destination / "first_scene.json")
                    report["selected_backend"] = backend
            atomic_json(output, report)
            if report["selected_backend"]:
                break
    return report


def renderer_failures(report):
    details = []
    for entry in report["results"]:
        code = entry.get("returncode")
        stderr = entry.get("stderr", "").strip().splitlines()
        reason = (
            entry.get("error") or entry.get("signal") or (stderr[-1] if stderr else "No RGB frame")
        )
        if code is not None:
            reason += f" (exit {code})"
        details.append(f"{entry['backend']}: {reason}")
    return " | ".join(details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/phase5/render_probe.json"))
    parser.add_argument(
        "--cpu", action="store_true", help="Prefer OSMesa and request software rendering."
    )
    parser.add_argument("--backend", choices=("egl", "osmesa"), default=os.environ.get("MUJOCO_GL"))
    args = parser.parse_args()
    if args.backend and args.backend not in {"egl", "osmesa"}:
        parser.error("MUJOCO_GL must be egl, osmesa, or unset.")
    report = probe_renderers(args.output, cpu=args.cpu, backend=args.backend)
    print(args.output)
    return 0 if report["selected_backend"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
