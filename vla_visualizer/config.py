"""Portable runtime paths and conservative, operator-controlled resource ceilings."""

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def path_setting(name: str, default: str) -> Path:
    path = Path(os.environ.get(name, default)).expanduser()
    return (ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def bounded_setting(name: str, default: int, minimum: int, maximum: int) -> int:
    value = int(os.environ.get(name, default))
    if not minimum <= value <= maximum:
        raise ValueError(f"{name}: {minimum}–{maximum} is the supported range.")
    return value


def model_downloads_enabled() -> bool:
    """An explicit model job may fetch its pinned public files on first use."""
    return (
        os.environ.get("VLA_DOWNLOAD_MODELS", "1") == "1"
        and os.environ.get("HF_HUB_OFFLINE", "").lower() not in {"1", "true", "yes", "on"}
    )


def cache_dir() -> Path:
    return path_setting("VLA_MODEL_CACHE", ".cache/huggingface/hub")


def artifact_root() -> Path:
    return path_setting("VLA_ARTIFACT_DIR", "outputs/jobs")


def worker_python(kind: str) -> str:
    is_libero = kind in {"simulation", "libero_training"}
    key = "VLA_SIM_PYTHON" if is_libero else "VLA_WORKER_PYTHON"
    configured = os.environ.get(key)
    if configured:
        # Preserve the virtual environment's entry point, even if it is a symlink.
        path = Path(configured).expanduser()
        return str(ROOT / path) if not path.is_absolute() else str(path)
    simulation = ROOT / ".venv-sim" / "bin" / "python"
    if is_libero and (simulation.exists() or simulation.is_symlink()):
        return str(simulation)
    return sys.executable


def sample_path() -> Path:
    return path_setting("VLA_SAMPLE", "assets/sample_inputs/so100_observation.json")


def training_data() -> Path:
    return path_setting("VLA_TRAINING_DATA", "assets/training/so100_episode0.parquet")
