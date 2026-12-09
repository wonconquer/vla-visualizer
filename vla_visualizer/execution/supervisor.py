"""Own one worker process group, lease and deadline independently of UI reruns."""

import json
import os
from pathlib import Path
import signal
import resource
import shutil
import subprocess
import sys
import time
import tempfile

from vla_visualizer.config import ROOT, bounded_setting, model_downloads_enabled
from vla_visualizer.execution.jobs import atomic_json, read_json
from vla_visualizer.execution.memory import container_memory_files, memory_pressure


def group_rss_kib(pid: int) -> int:
    total = 0
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            if int(stat[2]) == pid:  # process group
                total += process_rss_kib(entry)
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            pass
    return total


def process_rss_kib(proc_entry: Path) -> int:
    try:
        status = (proc_entry / "status").read_text()
        line = next((line for line in status.splitlines() if line.startswith("VmRSS:")), "VmRSS: 0")
        return int(line.split()[1])
    except (OSError, ValueError):
        return 0


def supervise(directory: Path, python: str) -> None:
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    status = read_json(directory / "status.json")
    config = read_json(directory / "config.json")
    start = time.monotonic()
    process = None
    peak_rss = 0
    peak_launcher_stack = None
    peak_bytes = 0
    reason = None
    env = {
        **os.environ,
        "VLA_SUPERVISED": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "0" if model_downloads_enabled() else "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "HF_HUB_ETAG_TIMEOUT": "10",
        "HF_HUB_DOWNLOAD_TIMEOUT": "30",
        "WANDB_MODE": "disabled",
        "OMP_NUM_THREADS": "8",
        "MKL_NUM_THREADS": "8",
    }
    simulation = config["kind"] == "simulation"
    launcher_pid = env.pop("VLA_JOB_LAUNCHER_PID", "")
    if simulation:
        env.update(PYTHONFAULTHANDLER="1", PYTHONUNBUFFERED="1")
    compact = (
        simulation and config.get("device") == "cpu"
        and env.get("VLA_SIM_CPU_PROFILE", "compact") == "compact"
    )
    budgets_to_watch = container_memory_files() if compact else []
    scratch = None
    try:
        if simulation and config.get("device") == "cpu":
            scratch = tempfile.TemporaryDirectory(prefix="vla-simulation-")
            env["VLA_SIM_TEMP_DIR"] = scratch.name
            if env.get("VLA_SIM_CPU_PROFILE", "compact") == "compact":
                env.update(
                    OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
                    MALLOC_ARENA_MAX="2", LP_NUM_THREADS="1",
                )
        reported_phase = None
        rss_limit = bounded_setting("VLA_MAX_RSS_MB", 2400 if compact else 16384, 256, 32768)
        with (directory / "worker.log").open("wb") as log:
            process = subprocess.Popen(
                [python, "-m", "vla_visualizer.execution.worker", str(directory)],
                cwd=ROOT,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            atomic_json(
                directory / "status.json",
                {
                    **status,
                    "state": "running",
                    "started_unix": time.time(),
                },
            )
            from vla_visualizer.execution.storage import usage, budgets

            budget = config.get("artifact_budget", budgets(config["kind"]))
            while process.poll() is None:
                worker_rss = group_rss_kib(process.pid)
                peak_rss = max(peak_rss, worker_rss)
                if simulation and launcher_pid.isdecimal():
                    launcher_rss = process_rss_kib(Path("/proc") / launcher_pid)
                    if launcher_rss:
                        supervisor_rss = process_rss_kib(Path("/proc/self"))
                        peak_launcher_stack = max(
                            peak_launcher_stack or 0, launcher_rss + supervisor_rss + worker_rss,
                        )
                if simulation and (directory / "progress.json").exists():
                    phase = read_json(directory / "progress.json").get("phase")
                    if phase != reported_phase:
                        print(
                            f"LIBERO {directory.name[:8]} | {phase} | peak worker RSS {peak_rss // 1024} MiB",
                            flush=True,
                        )
                        reported_phase = phase
                categories = usage(directory)
                size = sum(categories.values())
                peak_bytes = max(peak_bytes, size)
                pressure = memory_pressure(budgets_to_watch)
                memory_exceeded = bool(pressure) or peak_rss > rss_limit * 1024
                if (directory / "cancel").exists():
                    reason = "cancelled"
                elif time.monotonic() - start > config["max_seconds"]:
                    reason = "timed_out"
                elif (
                    any(categories[key] > budget[key] for key in budget)
                    or memory_exceeded
                ):
                    reason = "resource_limit"
                    atomic_json(
                        directory / "resource_limit.json",
                        {
                            "phase": "memory" if memory_exceeded else "storage",
                            "worker_limit_mib": rss_limit,
                            **pressure,
                            "used_by_category": categories,
                            "budget_by_category": budget,
                            "rss_kib": peak_rss,
                            "peak_launcher_stack_rss_kib_sampled": peak_launcher_stack,
                        },
                    )
                elif (directory / "worker.log").stat().st_size > 512 * 1024:
                    reason = "resource_limit"
                if reason:
                    try:
                        os.killpg(
                            process.pid,
                            signal.SIGKILL if reason == "resource_limit" and memory_exceeded else signal.SIGTERM,
                        )
                    except ProcessLookupError:
                        pass
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                    break
                time.sleep(0.25)
            if reason is None:
                reason = "completed" if process.returncode == 0 else "failed"
    except Exception as exc:
        reason = "failed"
        status["error"] = str(exc)[:1000]
    finally:
        if simulation:
            (directory / ".policy_rollout.staging.mp4").unlink(missing_ok=True)
        if process is not None:
            # Descendants are owned exclusively by this worker's process group.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if scratch is not None:
            scratch.cleanup()
        if (
            reason != "completed"
            and config["kind"] == "training"
            and not (directory / "result.json").exists()
        ):
            checkpoint = directory / "checkpoint"
            if checkpoint.exists():
                shutil.rmtree(checkpoint)
                atomic_json(
                    directory / "partial_checkpoint_cleanup.json",
                    {
                        "reason": "Removed only this interrupted job's incomplete checkpoint; metrics/error/status preserved",
                    },
                )
            staging = directory / ".checkpoint.staging"
            if staging.exists():
                shutil.rmtree(staging)
        elapsed = time.monotonic() - start
        simulation_summary = {}
        if simulation:
            simulation_summary = {
                "peak_launcher_stack_rss_kib_sampled": peak_launcher_stack,
                "policy_requests": 0,
                "control_steps": 0,
                "task_success": None,
                "rollout_termination": reason,
                "video_saved": False,
            }
            for name in ("rollout.json", "resource_limit.json", "preflight.json"):
                path = directory / name
                if not path.is_file():
                    continue
                try:
                    record = read_json(path)
                except (OSError, ValueError):
                    continue
                if name == "rollout.json":
                    simulation_summary.update(
                        policy_requests=len(record.get("requests", [])),
                        control_steps=len(record.get("steps", [])),
                        task_success=record.get("task_success"),
                        rollout_termination=record.get("termination") if reason == "completed" else reason,
                        video_saved=bool(record.get("video")),
                    )
                elif name == "resource_limit.json":
                    simulation_summary["resource_limit_phase"] = record.get("phase")
                    if record.get("phase") == "memory":
                        simulation_summary["worker_limit_mib"] = rss_limit
                        if "container_limit_bytes" in record:
                            simulation_summary["container_limit_bytes"] = record["container_limit_bytes"]
                elif "model_blockers" in record:
                    simulation_summary["model_files_present_at_preflight"] = not record["model_blockers"]
            print(
                f"LIBERO {directory.name[:8]} | {reason} | "
                + json.dumps(
                    {
                        "wall_seconds": round(elapsed, 3),
                        "peak_group_rss_kib_sampled": peak_rss,
                        **simulation_summary,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        atomic_json(
            directory / "status.json",
            {
                **status,
                **simulation_summary,
                "state": reason,
                "finished_unix": time.time(),
                "wall_seconds": elapsed,
                "peak_group_rss_kib_sampled": peak_rss,
                "returncode": process.returncode if process else None,
                "peak_artifact_bytes_sampled": peak_bytes,
                "artifact_bytes": sum(
                    p.stat().st_size for p in directory.rglob("*") if p.is_file()
                ),
            },
        )


if __name__ == "__main__":
    # fd remains open for the full worker lifetime, including exception cleanup.
    lease_fd = int(sys.argv[2])
    try:
        supervise(Path(sys.argv[1]), sys.argv[3])
    finally:
        os.close(lease_fd)
