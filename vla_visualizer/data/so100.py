"""Read pinned SO100 v2.1 episode files without migrating the source data."""

from functools import lru_cache
from io import BytesIO
import json
import shutil
import subprocess

from PIL import Image

from vla_visualizer.config import ROOT, path_setting
from vla_visualizer.adapters.smolvla_config import MVP_CHECKPOINT
from vla_visualizer.contracts import Observation


def dataset_root():
    return path_setting("VLA_DATASET_DIR", "assets/datasets/so100")


def _asset(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file() or not path.stat().st_size:
        raise ValueError("A prepared episode file is missing or invalid.")
    return path


def catalog():
    root = dataset_root()
    empty = {"episodes": {}, "remote_metadata": None, "prepared_episode_count": 0}
    try:
        data = json.loads((root / "catalog.json").read_text())
        if (data["repo"], data["revision"]) != (MVP_CHECKPOINT.dataset, MVP_CHECKPOINT.dataset_revision):
            return empty
        episodes = {}
        for key, item in data["episodes"].items():
            try:
                if (
                    not key.isdecimal()
                    or not 0 <= int(key) < 50
                    or not 1 <= item["frames"] <= 100_000
                    or set(item["videos"]) != set(dict(MVP_CHECKPOINT.camera_map))
                ):
                    continue
                for name in (item["parquet"], *item["videos"].values()):
                    _asset(root, name)
            except (KeyError, OSError, TypeError, ValueError):
                continue
            episodes[key] = item
    except (KeyError, AttributeError, TypeError, ValueError, OSError):
        return empty
    return {**data, "episodes": episodes, "prepared_episode_count": len(episodes)}


def decoder_available():
    return shutil.which("ffmpeg") is not None


def _read_episode(episode):
    import pyarrow.parquet as pq
    from vla_visualizer.adapters.smolvla import file_sha256

    prepared = catalog()
    item = prepared["episodes"].get(str(episode))
    if not item:
        raise ValueError("This episode is not prepared locally.")
    path = _asset(dataset_root(), item["parquet"])
    digest = file_sha256(path)
    if item.get("source_sha256", {}).get(item["parquet"], digest) != digest:
        raise ValueError("Dataset action file checksum changed.")
    rows = pq.read_table(path).to_pylist()
    if len(rows) != item["frames"]:
        raise ValueError("The dataset catalog and Parquet frame counts differ.")
    return prepared, item, rows, digest


def episode_rows(episode):
    return _read_episode(episode)[2]


def decode_frame(path, frame, fps=None):
    # For pinned constant-rate videos, seek to the preceding keyframe and let
    # FFmpeg discard frames up to just before the requested timestamp.
    # Without known timing, retain the exact frame-index selector.
    seek = ["-ss", f"{max(0, (frame - 0.25) / fps):.9f}"] if fps else []
    select = [] if fps else ["-vf", f"select=eq(n\\,{frame})"]
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-threads",
        "2",
        *seek,
        "-i",
        str(path),
        *select,
        "-frames:v",
        "1",
        "-vsync",
        "0",
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "-threads",
        "2",
        "pipe:1",
    ]
    result = subprocess.run(command, capture_output=True, timeout=45)
    if result.returncode or not result.stdout:
        raise RuntimeError(
            "Video frame decode failed: " + result.stderr.decode(errors="replace")[-1000:]
        )
    return Image.open(BytesIO(result.stdout)).convert("RGB")


def _video_digest(path):
    stat = path.stat()
    return _cached_video_digest(path, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


@lru_cache(maxsize=12)
def _cached_video_digest(path, inode, size, modified, changed):
    from vla_visualizer.adapters.smolvla import file_sha256

    return file_sha256(path)


def observation(episode, frame):
    prepared, item, rows, parquet_digest = _read_episode(episode)
    if not 0 <= frame < len(rows):
        raise ValueError("Frame index is outside this episode.")
    row = rows[frame]
    if row["episode_index"] != episode or row["frame_index"] != frame:
        raise ValueError("Parquet episode/frame indices do not match.")
    original = json.loads((ROOT / "assets/sample_inputs/so100_observation.json").read_text())
    instruction = prepared["tasks"][str(row["task_index"])]
    images = {}
    features = (prepared.get("remote_metadata") or {}).get("features", {})
    for key, name in item["videos"].items():
        path = _asset(dataset_root(), name)
        expected = item.get("source_sha256", {}).get(name)
        if expected and _video_digest(path) != expected:
            raise ValueError("Dataset camera file checksum changed: " + key)
        info = features.get(key, {}).get("info", {})
        fps = info.get("video.fps") if info.get("video.codec") == "av1" else None
        images[key] = decode_frame(path, frame, fps)
    provenance = {
        **original["provenance"],
        "episode_index": episode,
        "frame_index": frame,
        "timestamp_seconds": float(row["timestamp"]),
        "task_index": int(row["task_index"]),
        "sample_identity": f"dataset episode {episode} / frame {frame} / timestamp {row['timestamp']} / task_index {row['task_index']}",
        "recorded_instruction": instruction,
        "state_source": item["parquet"],
        "image_sources": item["videos"],
        "observation_source": "recorded dataset; not simulator",
        "sensor_acquisition_synchronization": "not independently measured; matched dataset frame/timestamp",
        "parquet_sha256": parquet_digest,
    }
    provenance.pop("image_sha256_by_camera", None)
    provenance.pop("image_sha256", None)
    return Observation(
        images=images,
        instruction=instruction,
        state=tuple(row["observation.state"]),
        provenance=provenance,
    )


def target_chunk(episode, frame, count=50):
    import torch

    rows = episode_rows(episode)
    if not 0 <= frame < len(rows):
        raise ValueError("Invalid target frame")
    valid = rows[frame : frame + count]
    if any(row["episode_index"] != episode for row in valid):
        raise ValueError("Future targets cross an episode boundary.")
    values = [row["action"] for row in valid]
    mask = [False] * len(values) + [True] * (count - len(values))
    values += [values[-1]] * (count - len(values))
    return torch.tensor(values, dtype=torch.float32), torch.tensor(mask, dtype=torch.bool)
