"""Test actual EGL and OSMesa rendering in isolated subprocesses."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from vla_visualizer.execution.jobs import atomic_json

CODE = '''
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
'''


def render_environment(backend, *, cpu):
    env = {"MUJOCO_GL": backend, "PYOPENGL_PLATFORM": backend}
    if cpu:
        env["LIBGL_ALWAYS_SOFTWARE"] = "1"
    return env


def probe_renderers(output, *, cpu=False, backend=None, check_cancel=lambda: None):
    backends = (backend,) if backend else ("osmesa", "egl") if cpu else ("egl", "osmesa")
    records = []
    for candidate in backends:
        check_cancel()
        try:
            result = subprocess.run(
                [sys.executable, "-c", CODE],
                env={**os.environ, **render_environment(candidate, cpu=cpu)},
                capture_output=True, text=True, timeout=30,
            )
            records.append({
                "backend": candidate, "returncode": result.returncode,
                "stdout": result.stdout[-2000:], "stderr": result.stderr[-2000:],
            })
        except subprocess.TimeoutExpired:
            records.append({"backend": candidate, "error": "Rendering exceeded the 30-second limit"})
    selected = next((entry["backend"] for entry in records if entry.get("returncode") == 0), None)
    report = {
        "selected_backend": selected, "results": records,
        "python_executable": sys.executable, "software_rendering_requested": cpu,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/phase5/render_probe.json"))
    parser.add_argument("--cpu", action="store_true", help="Prefer OSMesa and request software rendering.")
    parser.add_argument("--backend", choices=("egl", "osmesa"), default=os.environ.get("MUJOCO_GL"))
    args = parser.parse_args()
    if args.backend and args.backend not in {"egl", "osmesa"}:
        parser.error("MUJOCO_GL must be egl, osmesa, or unset.")
    report = probe_renderers(args.output, cpu=args.cpu, backend=args.backend)
    print(args.output)
    return 0 if report["selected_backend"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
