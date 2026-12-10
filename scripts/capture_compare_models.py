"""Run native OpenVLA or π₀ inference in an isolated GPU environment."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from vla_visualizer.data.model_recordings import (
    COURSE_INSTRUCTIONS, COURSE_RECORDINGS, DEMONSTRATION, INPUT_SHA256, MODELS, OPENVLA, OPENVLA_CODE,
    validate_recording,
)
from vla_visualizer.config import ROOT


LOCAL_RESULTS = ROOT / "outputs/local-model-inference"


def instruction_text(value):
    if not value.strip() or len(value) > 512 or not value.isprintable():
        raise argparse.ArgumentTypeError("Provide a non-empty, single-line instruction of up to 512 printable characters.")
    return value


def openvla_inputs(checkpoint, cache, device, sample, instructions, output):
    import numpy as np
    from PIL import Image
    import tensorflow as tf
    import torch
    from transformers import AutoModelForVision2Seq, AutoTokenizer
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    tf.config.set_visible_devices([], "GPU")
    loader = dict(cache_dir=cache, local_files_only=True)
    # Transformers 4.40.1's AutoProcessor consumes code_revision before
    # resolving its nested image processor. Pin both classes explicitly.
    reference = "openvla/openvla-7b--processing_prismatic."
    processor_class = get_class_from_dynamic_module(
        reference + "PrismaticProcessor", OPENVLA[0], code_revision=OPENVLA_CODE, **loader,
    )
    image_processor_class = get_class_from_dynamic_module(
        reference + "PrismaticImageProcessor", OPENVLA[0], code_revision=OPENVLA_CODE, **loader,
    )
    processor = processor_class(
        image_processor_class.from_pretrained(checkpoint, **loader),
        AutoTokenizer.from_pretrained(checkpoint, **loader),
    )
    model, loading = AutoModelForVision2Seq.from_pretrained(
        OPENVLA[0], **loader, revision=OPENVLA[1], code_revision=OPENVLA_CODE,
        trust_remote_code=True, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, use_safetensors=True,
        output_loading_info=True,
    )
    if loading["missing_keys"] or loading["mismatched_keys"] or loading["error_msgs"]:
        raise ValueError("OpenVLA checkpoint loading did not restore all required tensors.")
    model = model.requires_grad_(False).to(device).eval()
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
        tensors = processor(prompt, image, truncation=False).to(device, dtype=torch.bfloat16)
        max_positions = model.config.text_config.max_position_embeddings
        patch_count = model.vision_backbone.featurizer.patch_embed.num_patches
        if tensors["input_ids"].shape[-1] + patch_count + 8 > max_positions:
            raise ValueError("The instruction does not fit the OpenVLA model context.")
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
    tokenizer = next(step for step in pre.steps if hasattr(step, "input_tokenizer"))
    cases = []
    for instruction in instructions:
        flow = []

        def capture(*, x_t, timestep, **kwargs):
            result = native_denoise(x_t=x_t, timestep=timestep, **kwargs)
            flow.append({"iteration": len(flow), "time": timestep[0].item(),
                         "sample": x_t[0, :, :7].cpu().tolist(),
                         "velocity": result[0, :, :7].cpu().tolist()})
            return result

        expected = tokenizer.input_tokenizer(instruction + "\n", truncation=False)["input_ids"]
        if len(expected) > tokenizer.max_length:
            raise ValueError(f"The instruction exceeds the π₀ tokenizer limit of {tokenizer.max_length} tokens.")
        prepared = pre({**batched, "task": [instruction]})
        mask = prepared["observation.language.attention_mask"][0].bool()
        actual = prepared["observation.language.tokens"][0][mask].tolist()
        if actual != expected:
            raise ValueError("The π₀ processor did not preserve the instruction token IDs.")
        with torch.inference_mode(), patch.object(model.model, "denoise_step", capture):
            chunk = model.predict_action_chunk(prepared, noise=noise.clone())
            actions = post(chunk)[0].detach().cpu().tolist()
        cases.append({"instruction": instruction, "flow": flow, "actions": actions,
                      "instruction_token_ids": actual})
    return {"images": {"agentview": "agentview.png", "wrist": "wrist.png"},
            "state": sample["state"].tolist()}, cases, {"initial_noise": noise[0].cpu().tolist()}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("openvla", "pi0"))
    parser.add_argument("--cache", required=True, type=Path, help="Private Hugging Face cache")
    parser.add_argument("--device", required=True, help="One CUDA device, for example cuda:0")
    parser.add_argument("--output", required=True, type=Path, help="New result directory")
    parser.add_argument("--instruction", action="append", type=instruction_text,
                        help="Local experiment only. Repeat once for a matched comparison.")
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--pi0-tokenizer-revision",
                        help="Full immutable revision of google/paligemma-3b-pt-224")
    args = parser.parse_args(argv)
    args.output = args.output.resolve()
    args.cache = args.cache.resolve()
    if args.cache.is_relative_to(ROOT / "assets"):
        parser.error("Place the private model cache outside the deployable assets directory.")
    if args.instruction:
        if len(args.instruction) > 2 or len(set(args.instruction)) != len(args.instruction):
            parser.error("Provide one or two distinct local instructions.")
        if not args.output.is_relative_to(LOCAL_RESULTS) or args.output == LOCAL_RESULTS:
            parser.error("For custom instructions, choose a new directory under outputs/local-model-inference.")
    elif args.output.is_relative_to(ROOT / "assets") and args.output != COURSE_RECORDINGS / args.model:
        parser.error("Use the matching course directory or an output directory outside assets.")
    if args.output.exists():
        parser.error("Choose a new output directory.")
    if args.pi0_tokenizer_revision and not re.fullmatch(r"[0-9a-f]{40}", args.pi0_tokenizer_revision):
        parser.error("Provide a full, 40-character PaliGemma tokenizer commit.")
    if not re.fullmatch(r"cuda:[0-9]+", args.device):
        parser.error("Select one explicit CUDA device, for example cuda:0.")
    return parser, args


def main():
    parser, args = parse_args()
    import torch

    device = torch.device(args.device)
    if not torch.cuda.is_available() or device.index >= torch.cuda.device_count():
        parser.exit(2, f"{args.model} CUDA preflight: {args.device} is unavailable. No model was loaded.\n")
    with torch.cuda.device(device):
        free, _ = torch.cuda.mem_get_info(device)
        if not torch.cuda.is_bf16_supported():
            parser.exit(2, f"{args.model} CUDA preflight: {args.device} does not support BF16.\n")
    if free < 18 * 1024**3:
        parser.exit(2, f"{args.model} CUDA preflight: {free / 1024**3:.2f} GiB free. At least 18 GiB is required.\n")
    if args.model == "pi0" and not args.pi0_tokenizer_revision:
        parser.error("For π₀, set --pi0-tokenizer-revision to the approved PaliGemma snapshot commit.")
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError
    import numpy as np

    seed = 0
    purpose = "local" if args.instruction else "course"
    instructions = args.instruction or COURSE_INSTRUCTIONS
    started = perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    name, (_, (repo, revision)) = next((name, entry) for name, entry in MODELS.items() if entry[0] == args.model)
    options = dict(cache_dir=args.cache, local_files_only=not args.allow_download, max_workers=2)
    tokenizer = None
    if args.model == "openvla":
        snapshot_download("openvla/openvla-7b", revision=OPENVLA_CODE,
                          allow_patterns=["*.py"], **options)
    else:
        # Verify gated tokenizer access before downloading the large policy.
        try:
            tokenizer = Path(snapshot_download(
                "google/paligemma-3b-pt-224", revision=args.pi0_tokenizer_revision, **options,
                allow_patterns=["tokenizer*", "special_tokens_map.json", "config.json"],
            ))
        except GatedRepoError as exc:
            response = exc.response
            status = response.status_code if response is not None else "denied"
            parser.exit(
                2, f"π₀ tokenizer access was denied (HTTP {status}). Request access at "
                "https://huggingface.co/google/paligemma-3b-pt-224, sign in with the approved account, "
                "and retry the π₀ capture.\n",
            )
    path = Path(snapshot_download(repo, revision=revision, **options, allow_patterns=[
        "*.json", "*.safetensors", "*.model", "*.py",
    ]))
    demo = json.loads((DEMONSTRATION / "demo.json").read_text())
    sample_file = DEMONSTRATION / "demo.npz"
    if sha256(sample_file.read_bytes()).hexdigest() != INPUT_SHA256:
        raise ValueError("The course demonstration checksum differs.")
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
            "schema_version": 1, "purpose": purpose, "model": args.model, "checkpoint": repo,
            "revision": revision, "seed": seed, "input_source": demo, "inputs": inputs, "cases": cases,
            "execution": {"type": "new_inference", "device_name": torch.cuda.get_device_name(device),
                          "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device),
                          "wall_seconds_including_snapshot": perf_counter() - started},
            "runtime": {package: version(package) for package in
                        ("torch", "transformers", "lerobot" if tokenizer else "tensorflow-cpu")},
            "policy_dependencies": (
                {"tokenizer": "google/paligemma-3b-pt-224", "revision": args.pi0_tokenizer_revision}
                if tokenizer else {"remote_code": "openvla/openvla-7b", "revision": OPENVLA_CODE}
            ),
            **extra,
        }
        (target / "record.json").write_text(json.dumps(record, allow_nan=False, indent=2) + "\n")
        validate_recording(name, target, purpose=purpose)
        target.rename(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
