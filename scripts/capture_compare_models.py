"""Capture two native VLA predictions in an isolated GPU environment."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from vla_visualizer.data.model_recordings import (
    DEMONSTRATION, INPUT_SHA256, MODELS, OPENVLA, OPENVLA_CODE, VARIATION, load_model_recording,
)


def openvla_inputs(checkpoint, cache, device, sample, instructions, output):
    import numpy as np
    from PIL import Image
    import tensorflow as tf
    import torch
    from transformers import AutoModelForVision2Seq, AutoProcessor

    tf.config.set_visible_devices([], "GPU")
    loader = dict(revision=OPENVLA[1], code_revision=OPENVLA_CODE, cache_dir=cache,
                  local_files_only=True, trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(OPENVLA[0], **loader)
    model = AutoModelForVision2Seq.from_pretrained(
        OPENVLA[0], **loader, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
    ).to(device).eval()
    # Dataset RGB is already in training orientation. Match the official JPEG,
    # Lanczos resize and center-crop convention from the LIBERO evaluator.
    frame = tf.io.decode_jpeg(tf.image.encode_jpeg(sample["camera1"]), channels=3)
    frame = tf.image.resize(frame, (224, 224), method="lanczos3", antialias=True)
    frame = tf.cast(tf.clip_by_value(tf.round(frame), 0, 255), tf.uint8)
    half = (1 - np.sqrt(0.9)) / 2
    pixels = tf.image.crop_and_resize(tf.cast(frame[None], tf.float32) / 255,
                                      [[half, half, 1 - half, 1 - half]], [0], [224, 224])[0]
    image = Image.fromarray(tf.image.convert_image_dtype(tf.clip_by_value(pixels, 0, 1), tf.uint8, saturate=True).numpy())
    image.save(output / "agentview.png")
    stats = checkpoint / "dataset_statistics.json"
    if stats.is_file():
        model.norm_stats = json.loads(stats.read_text())
    unnorm = "libero_spatial"
    if model.get_action_dim(unnorm) != 7:
        raise ValueError("The checkpoint does not declare seven LIBERO Spatial controls.")
    cases = []
    for instruction in instructions:
        prompt = f"In: What action should the robot take to {instruction.lower()}?\nOut:"
        tensors = processor(prompt, image).to(device, dtype=torch.bfloat16)
        native_generate = model.generate
        trace = {}

        def capture(input_ids, **kwargs):
            sequence = native_generate(input_ids, **kwargs)
            trace["prompt_ids"] = input_ids[0].cpu().tolist()
            trace["generated_tokens"] = sequence[0, input_ids.shape[1]:].cpu().tolist()
            return sequence

        with torch.inference_mode(), patch.object(model, "generate", capture):
            action = model.predict_action(**tensors, unnorm_key=unnorm, do_sample=False)
        if len(trace["generated_tokens"]) != 7 or len(action) != 7:
            raise RuntimeError("The native policy did not generate seven action tokens.")
        cases.append({"instruction": instruction, "prompt": prompt, "actions": action.tolist(), **trace})
    return {"images": {"agentview": "agentview.png"}}, cases, {}


def pi0_inputs(checkpoint, tokenizer_path, device, sample, instructions, output, seed):
    import torch
    from PIL import Image
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi0.configuration_pi0 import PI0Config
    from lerobot.policies.pi0.modeling_pi0 import PI0Policy
    from safetensors.torch import load_file

    if version("lerobot") != "0.6.1":
        raise RuntimeError("Use LeRobot 0.6.1 for this π₀ capture.")
    config = PI0Config.from_pretrained(checkpoint)
    config.device = device
    # Capture the native Euler loop in eager mode rather than compiling the capture hook.
    config.compile_model = False
    config.gradient_checkpointing = False
    config.validate_features()
    expected_cameras = {"observation.images.image", "observation.images.image2", "observation.images.empty_camera_0"}
    if (config.chunk_size, config.max_action_dim, config.num_inference_steps) != (50, 32, 10) or (
        set(config.image_features) != expected_cameras or config.input_features["observation.state"].shape != (8,)
        or config.output_features["action"].shape != (7,)
    ):
        raise ValueError("The selected checkpoint does not match the reviewed π₀ schedule.")
    for filename, name in (("policy_preprocessor.json", "normalizer_processor"),
                           ("policy_postprocessor.json", "unnormalizer_processor")):
        artifact = json.loads((checkpoint / filename).read_text())
        step = next(step for step in artifact["steps"] if step.get("registry_name") == name)
        if not (checkpoint / step["state_file"]).is_file():
            raise ValueError(f"The checkpoint is missing statistics for {name}.")
    # The upstream convenience loader catches weight errors and may return
    # initialized weights. Load the reviewed key mapping strictly instead.
    model = PI0Policy(config)
    weights = load_file(str(checkpoint / "model.safetensors"))
    mapped = model._fix_pytorch_state_dict_keys(weights, config)
    model.load_state_dict(
        {key if key.startswith("model.") else "model." + key: value for key, value in mapped.items()},
        strict=True,
    )
    del weights, mapped
    model.requires_grad_(False).eval()
    # The processor registry needs π₀'s newline step before reading its JSON.
    from lerobot.policies.pi0 import processor_pi0  # noqa: F401

    pre, post = make_pre_post_processors(
        config, str(checkpoint), preprocessor_overrides={
            "device_processor": {"device": device},
            "tokenizer_processor": {"tokenizer_name": str(tokenizer_path)},
        },
    )
    batched = {"observation.state": torch.from_numpy(sample["state"]).unsqueeze(0)}
    for source, filename, feature in (
        ("camera1", "agentview.png", "observation.images.image"),
        ("camera2", "wrist.png", "observation.images.image2"),
    ):
        Image.fromarray(sample[source]).save(output / filename)
        batched[feature] = torch.from_numpy(sample[source]).permute(2, 0, 1).unsqueeze(0).float().div(255)
    noise = torch.randn((1, 50, 32), generator=torch.Generator().manual_seed(seed)).to(device)
    native_denoise = model.model.denoise_step
    cases = []
    for instruction in instructions:
        flow = []

        def capture(*, x_t, timestep, **kwargs):
            result = native_denoise(x_t=x_t, timestep=timestep, **kwargs)
            flow.append({"iteration": len(flow), "time": timestep[0].item(),
                         "sample": x_t[0, :, :7].cpu().tolist(),
                         "velocity": result[0, :, :7].cpu().tolist()})
            return result

        prepared = pre({**batched, "task": [instruction]})
        with torch.inference_mode(), patch.object(model.model, "denoise_step", capture):
            chunk = model.predict_action_chunk(prepared, noise=noise.clone())
            actions = post(chunk)[0].detach().cpu().tolist()
        mask = prepared["observation.language.attention_mask"][0].bool()
        cases.append({"instruction": instruction, "flow": flow, "actions": actions,
                      "instruction_token_ids": prepared["observation.language.tokens"][0][mask].tolist()})
    return {"images": {"agentview": "agentview.png", "wrist": "wrist.png"},
            "state": sample["state"].tolist()}, cases, {"initial_noise": noise[0].cpu().tolist()}


def main():
    import hashlib

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("openvla", "pi0"))
    parser.add_argument("--cache", required=True, type=Path, help="Private Hugging Face cache")
    parser.add_argument("--device", required=True, help="One CUDA device, for example cuda:0")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--pi0-tokenizer-revision",
                        help="Full immutable revision of google/paligemma-3b-pt-224")
    args = parser.parse_args()
    import torch

    device = torch.device(args.device)
    if device.type != "cuda" or device.index is None or not torch.cuda.is_available():
        parser.exit(2, "Capture requires one accessible CUDA device, selected explicitly.\n")
    if device.index >= torch.cuda.device_count():
        parser.exit(2, "The selected CUDA device is unavailable.\n")
    free, _ = torch.cuda.mem_get_info(device)
    if free < 18 * 1024**3:
        parser.exit(2, "Capture requires at least 18 GiB free on the selected GPU.\n")
    if args.output.exists():
        parser.error("Choose a new output directory.")
    if args.model == "pi0":
        import re

        if not re.fullmatch(r"[0-9a-f]{40}", args.pi0_tokenizer_revision or ""):
            parser.error("For π₀, set --pi0-tokenizer-revision to the approved PaliGemma snapshot commit.")
    from huggingface_hub import snapshot_download
    import numpy as np

    seed = 0
    torch.manual_seed(seed)
    name, (_, (repo, revision)) = next((name, entry) for name, entry in MODELS.items() if entry[0] == args.model)
    options = dict(cache_dir=args.cache, local_files_only=not args.allow_download, max_workers=2)
    path = Path(snapshot_download(repo, revision=revision, **options, allow_patterns=[
        "*.json", "*.safetensors", "*.model", "*.py",
    ]))
    tokenizer = None
    if args.model == "openvla":
        snapshot_download("openvla/openvla-7b", revision=OPENVLA_CODE,
                          allow_patterns=["*.py"], **options)
    else:
        tokenizer = Path(snapshot_download("google/paligemma-3b-pt-224",
                         revision=args.pi0_tokenizer_revision, **options,
                         allow_patterns=["tokenizer*", "special_tokens_map.json", "config.json"]))
    demo = json.loads((DEMONSTRATION / "demo.json").read_text())
    sample_file = DEMONSTRATION / "demo.npz"
    if hashlib.sha256(sample_file.read_bytes()).hexdigest() != INPUT_SHA256:
        raise ValueError("The course demonstration checksum differs.")
    instructions = [demo["instruction"], VARIATION]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        target = Path(temporary) / "recording"
        target.mkdir()
        with np.load(sample_file, allow_pickle=False) as sample:
            if args.model == "openvla":
                inputs, cases, extra = openvla_inputs(path, str(args.cache), str(device), sample, instructions, target)
            else:
                inputs, cases, extra = pi0_inputs(path, tokenizer, str(device), sample, instructions, target, seed)
        record = {
            "schema_version": 1, "model": args.model, "checkpoint": repo, "revision": revision,
            "seed": seed, "input_source": demo, "inputs": inputs, "cases": cases,
            "runtime": {package: version(package) for package in
                        ("torch", "transformers", "lerobot" if tokenizer else "tensorflow-cpu")},
            "policy_dependencies": (
                {"tokenizer": "google/paligemma-3b-pt-224", "revision": args.pi0_tokenizer_revision}
                if tokenizer else {"remote_code": "openvla/openvla-7b", "revision": OPENVLA_CODE}
            ),
            **extra,
        }
        (target / "record.json").write_text(json.dumps(record, allow_nan=False, indent=2) + "\n")
        load_model_recording(name, target)
        target.rename(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
