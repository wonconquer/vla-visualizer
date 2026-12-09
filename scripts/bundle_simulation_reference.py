"""Package one completed course run for visitors without a live simulator."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from vla_visualizer.config import ROOT
from vla_visualizer.simulation.compatibility import MODEL, REVISION, SUITE, TASK_ID
from vla_visualizer.ui.rollout_viewer import local_file


def bundle(run_dir, output):
    record_path = run_dir / "rollout.json"
    raw = record_path.read_bytes()
    run = json.loads(raw)
    result = json.loads((run_dir / "result.json").read_text())
    if (
        result["run_id"] != run["run_id"]
        or run["run_id"] != run_dir.name
        or (run["model"], run["revision"], run["suite"], run["task_id"])
        != (MODEL, REVISION, SUITE, TASK_ID)
        or not run["inference_success"]
        or not run["simulator_integration_success"]
        or not run["cleanup_completed"]
        or run["termination"] != result["termination"]
        or run["task_success"] != result["task_success"]
        or not run.get("video")
        or len(run["frames"]) < 2
    ):
        raise ValueError(
            "A completed policy-stepped task-0 rollout with its own video is required."
        )
    steps = run["steps"]
    if not steps or [s["simulator_control_step"] for s in steps] != list(
        range(1, run["control_steps"] + 1)
    ):
        raise ValueError("Incomplete control step history.")
    requests = {r["id"]: r for r in run["requests"]}
    linked = []
    for s in steps:
        request = requests[s["inference_id"]]
        link = {
            "action_index": s["chunk_action_index"],
            "control_step": s["simulator_control_step"],
        }
        if link not in request["executed"] or len(s["applied_action"]) != len(run["action_names"]):
            raise ValueError("An applied action has no matching inference request.")
        linked.append(
            {
                **{
                    k: s[k]
                    for k in (
                        "simulator_control_step",
                        "inference_id",
                        "chunk_action_index",
                        "applied_action",
                        "reward",
                        "is_success",
                    )
                },
                "observation_control_step": request["observation_control_step"],
            }
        )

    # At most twelve original PNGs keep the interactive view small. The MP4 retains all recorded frames.
    frames = run["frames"]
    count = min(len(frames), 12)
    chosen = [frames[round(i * (len(frames) - 1) / (count - 1))] for i in range(count)]
    if frames[0]["control_step"] != 0 or any(f["control_step"] > len(steps) for f in frames):
        raise ValueError("Frame positions lie outside the recorded episode.")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary) / "recording"
        staging.mkdir()
        media = {}
        sources = []
        for f in chosen:
            original = local_file(run_dir, f["file"])
            name = f"scene_{f['control_step']:04d}.png"
            copyfile(original, staging / name)
            media[name] = sha256((staging / name).read_bytes()).hexdigest()
            sources.append(
                {
                    "file": name,
                    "control_step": f["control_step"],
                    "simulator_time": f["simulator_time"],
                }
            )
        copyfile(local_file(run_dir, run["video"]["file"]), staging / "rollout.mp4")
        media["rollout.mp4"] = sha256((staging / "rollout.mp4").read_bytes()).hexdigest()
        summary = {
            k: run[k]
            for k in (
                "run_id",
                "model",
                "revision",
                "suite",
                "task_id",
                "seed",
                "instruction",
                "control_steps",
                "termination",
                "task_success",
                "action_names",
                "versions",
                "render_backend",
                "control_hz",
                "replan_actions",
            )
        }
        summary.update(
            frames=sources,
            steps=linked,
            media_sha256=media,
            source_rollout_sha256=sha256(raw).hexdigest(),
        )
        (staging / "record.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        staging.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "assets/education/libero_reference")
    args = parser.parse_args()
    bundle(args.run_directory, args.output)
