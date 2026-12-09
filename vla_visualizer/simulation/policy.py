"""Independent LIBERO policy; never imports SO100 statistics or action semantics."""

from contextlib import nullcontext
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

from vla_visualizer.simulation.compatibility import model_cache as cache_dir
from vla_visualizer.simulation.compatibility import (
    MODEL,
    REVISION,
    CAMERA_MAP,
    STATE_NAMES,
    backbone_cache,
)


def verify_checkpoint_files(source, expected, *, compact):
    """Verify the pinned files once, before the checkpoint is mapped by the policy."""
    from vla_visualizer.adapters.smolvla import file_sha256

    checksums = {}
    for name, reference in expected.items():
        path = source / name
        if compact and name == "model.safetensors":
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                offset = 0
                while block := stream.read(4 * 1024**2):
                    digest.update(block)
                    # Each consumed range can be reclaimed before safetensors maps the file.
                    if hasattr(os, "posix_fadvise"):
                        try:
                            os.posix_fadvise(stream.fileno(), offset, len(block), os.POSIX_FADV_DONTNEED)
                        except OSError:
                            pass
                    offset += len(block)
            checksums[name] = digest.hexdigest()
        else:
            checksums[name] = file_sha256(path)
        if checksums[name] != reference:
            raise ValueError(f"Pinned LIBERO checkpoint checksum mismatch: {name}")
    return checksums


class LiberoPolicy:
    def __init__(self, device="cpu", seed=0):
        self.device, self.seed = device, seed
        self.policy = None
        self.request_index = 0

    def load(self, checkpoint_dir=None):
        import torch
        from vla_visualizer.adapters.smolvla import (
            BACKBONE,
            BACKBONE_FILES,
            BACKBONE_REVISION,
            CHECKPOINT_FILES,
            SmolVLAAdapter,
        )
        from vla_visualizer.contracts import LoadOptions
        from lerobot.envs.configs import LiberoEnv
        from lerobot.envs.factory import make_env_pre_post_processors
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from safetensors.torch import load_file

        tick = perf_counter()
        options = LoadOptions(device=self.device, cache_dir=str(cache_dir()))
        source = Path(
            SmolVLAAdapter._snapshot(
                MODEL, REVISION, (*CHECKPOINT_FILES, "train_config.json"), options
            )
        )
        from vla_visualizer.simulation.cpu_runtime import cpu_profile, load_cpu_policy
        from vla_visualizer.simulation.training import _fixture_manifest

        compact = self.device == "cpu" and cpu_profile()
        expected = _fixture_manifest()["base_artifact_sha256"]
        if set(expected) != set((*CHECKPOINT_FILES, "train_config.json")):
            raise ValueError("The pinned LIBERO checkpoint file list differs from the verified manifest.")
        checksums = verify_checkpoint_files(source, expected, compact=compact)
        config = SmolVLAConfig.from_pretrained(source)
        if (
            tuple(config.image_features) != tuple(dst for _, dst in CAMERA_MAP)
            or config.input_features["observation.state"].shape != (8,)
            or config.action_feature.shape != (7,)
        ):
            raise ValueError(
                "LIBERO checkpoint feature schema is incompatible with the native processor"
            )
        training = json.loads((source / "train_config.json").read_text())
        env_training = training["env"]
        if (
            training["dataset"]["repo_id"] != "lerobot/libero"
            or env_training["type"] != "libero"
            or env_training["control_mode"] != "relative"
            or env_training["camera_name"] != "agentview_image,robot0_eye_in_hand_image"
        ):
            raise ValueError("Checkpoint environment, control mode or camera identity mismatch")
        self.stats = {}
        for processor_file in ("policy_preprocessor.json", "policy_postprocessor.json"):
            processor = json.loads((source / processor_file).read_text())
            if processor_file.startswith("policy_pre"):
                rename = next(
                    step
                    for step in processor["steps"]
                    if step["registry_name"] == "rename_observations_processor"
                )
                if rename["config"]["rename_map"] != dict(CAMERA_MAP):
                    raise ValueError("Checkpoint processor camera mapping mismatch")
            step = next(s for s in processor["steps"] if "normalizer" in s["registry_name"])
            tensors = load_file(str(source / step["state_file"]))
            for feature, width in (("action", 7), ("observation.state", 8)):
                if processor_file.startswith("policy_post") and feature != "action":
                    continue
                for stat in ("mean", "std"):
                    tensor = tensors[f"{feature}.{stat}"]
                    if (
                        tensor.shape != (width,)
                        or not tensor.isfinite().all()
                        or (stat == "std" and not (tensor > 0).all())
                    ):
                        raise ValueError("Checkpoint normalization statistics failed validation")
                    if feature in self.stats and stat in self.stats[feature]:
                        if self.stats[feature][stat] != tensor.tolist():
                            raise ValueError("Pre/post action statistics differ.")
                    self.stats.setdefault(feature, {})[stat] = tensor.tolist()
        backbone = SmolVLAAdapter._snapshot(
            BACKBONE,
            BACKBONE_REVISION,
            BACKBONE_FILES,
            replace(options, cache_dir=str(backbone_cache())),
        )
        config.device, config.load_vlm_weights, config.vlm_model_name = self.device, False, backbone
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable.")
        torch.set_num_threads(2 if compact else 8)
        if compact:
            policy = load_cpu_policy(SmolVLAPolicy, source, config)
        else:
            policy = SmolVLAPolicy.from_pretrained(source, config=config, strict=True).float()
        self.policy = policy.requires_grad_(False).eval()
        self.policy.reset()
        self.pre, self.post = make_pre_post_processors(
            config,
            str(source),
            preprocessor_overrides={
                "device_processor": {"device": self.device},
                "tokenizer_processor": {"tokenizer_name": backbone},
            },
        )
        self.env_pre, self.env_post = make_env_pre_post_processors(LiberoEnv(), config)
        self.generator = torch.Generator(device=self.device).manual_seed(self.seed)
        self.metadata = {
            "model": MODEL,
            "revision": REVISION,
            "artifact_sha256": checksums,
            "load_seconds": perf_counter() - tick,
            "weight_precision": "checkpoint-native BF16/FP32" if compact else "FP32",
            "state_names": STATE_NAMES,
            "normalization_source": "Native processor statistics from the immutable checkpoint",
            "training_dataset": training["dataset"]["repo_id"],
            "training_dataset_revision_recorded": training["dataset"].get("revision"),
            "camera_order": CAMERA_MAP,
            "statistics": self.stats,
        }

        self.validated_instruction = None
        if checkpoint_dir is not None:
            from vla_visualizer.simulation.training import apply_checkpoint

            self.metadata["trained_checkpoint"] = apply_checkpoint(
                self.policy.model.action_out_proj, Path(checkpoint_dir), self.metadata
            )

    def prepare(self, raw, instruction):
        from lerobot.envs.utils import preprocess_observation

        processed = self.env_pre(preprocess_observation(batch_observation(raw)))
        raw_state = processed["observation.state"].clone()
        if raw_state.shape != (1, len(STATE_NAMES)) or not raw_state.isfinite().all():
            raise ValueError("Expected a finite 8D LIBERO policy state.")
        # Retain actual post-env-processor camera pixels, before model resize/pad.
        images = {
            key: tensor[0].permute(1, 2, 0).mul(255).round().byte().cpu().numpy()
            for key, tensor in processed.items()
            if key.startswith("observation.images.")
        }
        processed["task"] = [instruction]
        prepared = self.pre(processed)
        if instruction != self.validated_instruction:
            # The native preprocessor appends a newline before tokenization.
            # Explicitly detect truncation so distinct student prompts cannot silently coincide.
            stage = next(step for step in self.pre.steps if hasattr(step, "input_tokenizer"))
            text = instruction if instruction.endswith("\n") else instruction + "\n"
            expected_ids = stage.input_tokenizer(text, padding=False, truncation=False)["input_ids"]
            tokens, mask = (
                prepared["observation.language.tokens"],
                prepared["observation.language.attention_mask"],
            )
            actual_ids = tokens[0][mask[0].bool()].cpu().tolist()
            if len(expected_ids) > stage.max_length:
                raise ValueError(
                    f"The instruction exceeds the policy limit of {stage.max_length} tokens."
                )
            if actual_ids != expected_ids:
                raise ValueError("The policy input tokens do not match the submitted instruction.")
            self.metadata.update(
                model_input_instruction=instruction, instruction_token_ids=actual_ids
            )
            self.validated_instruction = instruction
        for original, destination in CAMERA_MAP:
            if original not in images or tuple(prepared[destination].shape) != (1, 3, 256, 256):
                raise ValueError(
                    f"LIBERO camera did not match the expected model input: {destination}"
                )
        import torch

        expected = (
            raw_state.to(self.device)
            - torch.tensor(self.stats["observation.state"]["mean"], device=self.device)
        ) / (torch.tensor(self.stats["observation.state"]["std"], device=self.device) + 1e-8)
        torch.testing.assert_close(prepared["observation.state"], expected)
        return prepared, raw_state[0].tolist(), images

    def predict(self, prepared, raw_state, capture=False):
        import torch
        from vla_visualizer.contracts import CaptureOptions
        from vla_visualizer.adapters.smolvla_inspection import SmolVLAInspection

        policy = self.policy
        # Source-reviewed modules are checked against the actual loaded model.
        # Missing/bypassed points fail rather than inventing hidden values.
        inspection = (
            SmolVLAInspection(
                policy,
                CaptureOptions(enabled=True),
                CAMERA_MAP,
                state_description="LIBERO 8D eef position / axis-angle / gripper qpos native normalization",
                action_description="LIBERO relative OSC_POSE 7D native inverse normalization",
            )
            if capture
            else None
        )
        hook_before = sum(len(m._forward_hooks) for m in policy.modules())
        if self.device == "cuda":
            torch.cuda.synchronize()
        tick = perf_counter()
        with torch.inference_mode():
            noise = torch.randn(
                (1, policy.config.chunk_size, policy.config.max_action_dim),
                generator=self.generator,
                device=self.device,
            )
            if inspection:
                inspection.capture_inputs(prepared, raw_state, noise)
            with inspection.hooks if inspection else nullcontext():
                normalized = policy.predict_action_chunk(dict(prepared), noise=noise)
            actions = self.post(normalized)
            expected = normalized.cpu() * torch.tensor(self.stats["action"]["std"]) + torch.tensor(
                self.stats["action"]["mean"]
            )
            torch.testing.assert_close(actions.cpu(), expected, rtol=1e-5, atol=1e-6)
            if actions.shape != (1, 50, 7) or not actions.isfinite().all():
                raise RuntimeError("Invalid LIBERO 50-by-7 action chunk.")
            captured = inspection.finish(normalized, actions) if inspection else {}
        if self.device == "cuda":
            torch.cuda.synchronize()
        if sum(len(m._forward_hooks) for m in policy.modules()) != hook_before:
            raise RuntimeError("Capture hook cleanup failed")
        self.request_index += 1
        return actions[0].cpu(), asdict_capture(captured), perf_counter() - tick

    def action(self, row):
        return self.env_post({"action": row.unsqueeze(0)})["action"][0].cpu().numpy()

    def close(self):
        import gc

        self.policy = None
        gc.collect()


def asdict_capture(value):
    from dataclasses import is_dataclass

    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, dict):
        return {k: asdict_capture(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [asdict_capture(v) for v in value]
    return value


def batch_observation(value):
    """Native env processor expects batched nested state as in official vector eval."""
    import numpy as np

    if isinstance(value, dict):
        return {key: batch_observation(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return np.expand_dims(value, axis=0)
    return value
