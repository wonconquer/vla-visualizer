"""Reduced-memory CPU rendering and checkpoint loading for live policy inference."""
import os
from pathlib import Path
import shutil


def cpu_profile():
    return os.environ.get("VLA_SIM_CPU_PROFILE") == "compact"


MAX_RENDER_TEXTURE_SIDE = 256


def prepare_scene_assets(source, target, manifest):
    """Derive render textures from verified source files in a private run directory."""
    from PIL import Image

    resized = {}
    for name in manifest["files"]:
        src, dest = source / name, target / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if src.suffix.lower() in {".png", ".jpg", ".jpeg"}:
            with Image.open(src) as image:
                if max(image.size) > MAX_RENDER_TEXTURE_SIDE:
                    before = image.size
                    image.thumbnail((MAX_RENDER_TEXTURE_SIDE, MAX_RENDER_TEXTURE_SIDE), Image.Resampling.LANCZOS)
                    image.save(dest)
                    resized[name] = {"source_size": before, "render_size": image.size}
                    continue
        shutil.copyfile(src, dest)
    return resized


def load_cpu_policy(cls, source, config):
    from accelerate import init_empty_weights
    from safetensors.torch import load_file

    # Keep initialized nonpersistent buffers such as rotary frequencies on CPU.
    with init_empty_weights(include_buffers=False):
        policy = cls(config)
    weights = load_file(str(Path(source) / "model.safetensors"), device="cpu")
    policy.load_state_dict(weights, strict=True, assign=True)
    if any(value.is_meta for value in (*policy.parameters(), *policy.buffers())):
        raise RuntimeError("The CPU simulation policy has uninitialized parameters or buffers.")
    return policy
