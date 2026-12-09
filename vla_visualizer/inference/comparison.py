"""Compare measured SO100 predictions only after verifying matched conditions."""

from hashlib import sha256
import json
import math

from vla_visualizer.inference.replay import language_rows, state_rows
from vla_visualizer.adapters.smolvla_config import MVP_CHECKPOINT


def noise_fingerprint(run):
    loop = run["capture"]["intermediates"].get("extended_capture", {}).get("full_loop", [])
    if not loop or "x_before" not in loop[0]:
        raise ValueError("Not recorded: full initial noise is required for a matched comparison.")
    return sha256(json.dumps(loop[0]["x_before"], separators=(",", ":")).encode()).hexdigest()


def compare_runs(baseline, variation):
    a, b = baseline["manifest"], variation["manifest"]
    for field in [
        "checkpoint",
        "revision",
        "dataset",
        "dataset_revision",
        "sample_identity",
        "seed",
        "device",
        "software_versions",
    ]:
        if a.get(field) is None or a[field] != b.get(field):
            raise ValueError("Unmatched experiment field: " + field)
    if a["checkpoint"] != MVP_CHECKPOINT.repo_id or a["revision"] != MVP_CHECKPOINT.revision:
        raise ValueError("Numeric comparison supports only the verified SO100 action convention.")
    if not baseline["images"] or set(baseline["images"]) != set(variation["images"]):
        raise ValueError("Unmatched policy cameras.")
    for camera, image in baseline["images"].items():
        if image["png_base64"] != variation["images"][camera]["png_base64"]:
            raise ValueError("Unmatched camera pixels: " + camera)
    sa = state_rows(baseline["capture"], baseline["view_spec"])
    sb = state_rows(variation["capture"], variation["view_spec"])
    if not sa or sa != sb:
        raise ValueError("Raw or normalized state differs.")
    if (
        baseline["capture"]["intermediates"]["vision"]
        != variation["capture"]["intermediates"]["vision"]
    ):
        raise ValueError("Camera processing geometry differs.")
    for r in [baseline, variation]:
        m = r["capture"]["metadata"]
        if not all(
            m.get(key)
            for key in [
                "strict_loading",
                "normalization_verified",
                "action_postprocessing_verified",
            ]
        ):
            raise ValueError("Inference safeguards are unavailable.")
        tokens = language_rows(r["capture"], reveal_padding=True)
        if not tokens:
            raise ValueError("Not recorded: tokenizer IDs/masks are required.")
        native = next(
            s
            for s in r["capture"]["intermediates"]["stages"]
            if s["stage_name"] == "language_tokenization"
        )
        if native["context"]["task"] != [r["manifest"]["instruction"] + "\n"]:
            raise ValueError("Displayed instruction differs from native tokenizer task.")
    noise = noise_fingerprint(baseline)
    if noise != noise_fingerprint(variation):
        raise ValueError("Initial inference noise differs.")
    acts_a, acts_b = baseline["capture"]["actions"], variation["capture"]["actions"]
    if len(acts_a) != 50 or len(acts_b) != 50 or any(len(row) != 6 for row in acts_a + acts_b):
        raise ValueError("Expected native SO100 50-by-6 chunks.")
    if not all(math.isfinite(v) for row in acts_a + acts_b for v in row):
        raise ValueError("Nonfinite comparison actions.")
    names = baseline["view_spec"]["joint_names"]
    if names != variation["view_spec"]["joint_names"]:
        raise ValueError("Action order differs.")
    rows = []
    for j, name in enumerate(names):
        differences = [y[j] - x[j] for x, y in zip(acts_a, acts_b, strict=True)]
        rows.append(
            {
                "dimension": name,
                "unit": "calibrated degrees" if j < 5 else "calibrated gripper percentage points",
                "mean_absolute_difference": sum(map(abs, differences)) / 50,
                "max_absolute_difference": max(map(abs, differences)),
            }
        )
    return {
        "schema_version": 1,
        "status": "matched measurements",
        "baseline_capture_id": a["run_id"],
        "variation_capture_id": b["run_id"],
        "baseline_instruction": a["instruction"],
        "variation_instruction": b["instruction"],
        "checkpoint": a["checkpoint"],
        "revision": a["revision"],
        "sample_identity": a["sample_identity"],
        "seed": a["seed"],
        "device": a["device"],
        "initial_noise_sha256": noise,
        "matched_camera_pixels": True,
        "matched_raw_and_normalized_state": True,
        "matched_processing_geometry": True,
        "differences_by_dimension": rows,
        "simulator_control_steps": 0,
        "task_success": None,
        "interpretation": "Prediction differences on a fixed recorded observation; task completion was not evaluated.",
    }
