"""Small, model-specific inference records. The web runtime never imports GPU policies."""

import json
import math
from pathlib import Path

from vla_visualizer.config import ROOT

OPENVLA = ("openvla/openvla-7b-finetuned-libero-spatial", "962318cec55ac10993ff0f5f43eda9a270b4c873")
OPENVLA_CODE = "47a0ec7fc4ec123775a391911046cf33cf9ed83f"
PI0 = ("lerobot/pi0_libero_finetuned_v044", "45dcc8fc0e02601c8ccf0554fbd1d26a55070c1f")
MODELS = {"OpenVLA": ("openvla", OPENVLA), "π₀": ("pi0", PI0)}
ACTION_LABELS = ("Translation X", "Translation Y", "Translation Z", "Rotation X",
                 "Rotation Y", "Rotation Z", "Gripper")
DEMONSTRATION = ROOT / "assets/training/libero_projection"
COURSE_RECORDINGS = ROOT / "assets/education/model_recordings"
COURSE_INSTRUCTIONS = (
    "pick up the black bowl between the plate and the ramekin and place it on the plate",
    "move the black bowl between the plate and the ramekin onto the plate",
)
INPUT_IDENTITY = ("lerobot/libero", "a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4", 1401, 0)
INPUT_SHA256 = "ac2737e6abf252814db53643bdc17e82fa9d0d7ced17b011610dbbfd9f1686a9"
VARIATION = COURSE_INSTRUCTIONS[1]


def _array(value, shape):
    if not shape:
        return type(value) in (float, int) and math.isfinite(value)
    return isinstance(value, list) and len(value) == shape[0] and all(
        _array(item, shape[1:]) for item in value
    )


def _token_ids(value):
    return isinstance(value, list) and 0 < len(value) <= 2048 and all(
        type(token) is int and token >= 0 for token in value
    )


def load_model_recording(model, directory=None):
    slug, _ = MODELS[model]
    folder = (Path(directory) if directory is not None else COURSE_RECORDINGS / slug).resolve()
    if not (folder / "record.json").is_file():
        return None
    return folder, validate_recording(model, folder, purpose="course")


def validate_recording(model, folder, *, purpose):
    slug, identity = MODELS[model]
    path = folder / "record.json"
    if path.stat().st_size > 2 * 1024**2:
        raise ValueError("The recorded inference exceeds the 2 MiB lesson limit.")
    record = json.loads(path.read_text())
    if record.get("schema_version") != 1 or (record.get("checkpoint"), record.get("revision")) != identity:
        raise ValueError("The recorded checkpoint does not match the selected model.")
    if record.get("model") != slug or type(record.get("seed")) is not int:
        raise ValueError("The recorded model or seed is invalid.")
    # Older schema-1 course recordings did not include a purpose marker.
    if record.get("purpose", "course") != purpose:
        raise ValueError("This recording is for a different use.")
    source = record["input_source"]
    if (
        tuple(source.get(key) for key in ("dataset", "dataset_revision", "episode_index", "frame_index"))
        != INPUT_IDENTITY or source.get("decoded_data_sha256") != INPUT_SHA256
    ):
        raise ValueError("The source observation is not the pinned LIBERO demonstration.")
    inputs = record["inputs"]
    cameras = {"agentview"} if slug == "openvla" else {"agentview", "wrist"}
    if set(inputs["images"]) != cameras or (slug == "pi0" and not _array(inputs["state"], (8,))):
        raise ValueError("The recording is missing a required observation.")
    for filename in inputs["images"].values():
        source = (folder / filename).resolve()
        if (
            not source.is_relative_to(folder) or source.suffix != ".png"
            or not source.is_file() or source.stat().st_size > 1024**2
        ):
            raise ValueError("A recorded camera image is invalid.")
    cases = record["cases"]
    instructions = tuple(case["instruction"] for case in cases)
    if purpose == "course":
        if instructions != COURSE_INSTRUCTIONS or record["seed"] != 0:
            raise ValueError("Course recordings require the fixed instruction pair and seed 0.")
    elif len(instructions) not in (1, 2) or not all(
        isinstance(instruction, str) and instruction for instruction in instructions
    ) or len(set(instructions)) != len(instructions):
        raise ValueError("Record one or two distinct local instructions.")
    for case in cases:
        if slug == "openvla":
            if (
                not _array(case["actions"], (7,)) or len(case["generated_tokens"]) != 7
                or not _token_ids(case["generated_tokens"]) or not _token_ids(case["prompt_ids"])
                or not isinstance(case["prompt"], str)
            ):
                raise ValueError("OpenVLA requires seven measured action tokens and decoded values.")
        else:
            steps = case["flow"]
            if (
                not _array(record["initial_noise"], (50, 32))
                or not _array(case["actions"], (50, 7)) or not _token_ids(case["instruction_token_ids"])
                or len(steps) != 10
                or any(
                    step["iteration"] != i or not _array(step["time"], ())
                    or not _array(step["sample"], (50, 7)) or not _array(step["velocity"], (50, 7))
                    for i, step in enumerate(steps)
                )
                or any(a["time"] <= b["time"] for a, b in zip(steps, steps[1:]))
                or steps[0]["sample"] != [row[:7] for row in record["initial_noise"]]
            ):
                raise ValueError("The π₀ recording has an incomplete native flow trace.")
    return record
