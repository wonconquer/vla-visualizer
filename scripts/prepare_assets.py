"""Prepare a reviewed minimal asset list shared by the reviewed LIBERO Spatial tasks."""

import argparse
import json
from pathlib import Path, PurePosixPath

from vla_visualizer.simulation.tasks import TASKS
from vla_visualizer.simulation.compatibility import (
    ASSETS_REPO,
    ASSETS_REVISION,
    TASK_NAME,
    assets_dir,
)

TASK_XML = (
    "scenes/libero_tabletop_base_style.xml",
    "articulated_objects/flat_stove.xml",
    "articulated_objects/wooden_cabinet.xml",
    "stable_hope_objects/cookies/cookies.xml",
    "stable_scanned_objects/akita_black_bowl/akita_black_bowl.xml",
    "stable_scanned_objects/glazed_rim_porcelain_ramekin/glazed_rim_porcelain_ramekin.xml",
    "stable_scanned_objects/plate/plate.xml",
)
TASK_TEXTURES = (
    "textures/light-gray-floor-tile.png",
    "textures/light-gray-plaster.png",
)
MAX_BYTES = 64 * 1024**2


def task_files(api, fetch):
    """Follow referenced meshes, textures, and includes from the task's MJCF roots."""
    from posixpath import normpath
    from xml.etree import ElementTree

    sizes = {}
    pending = list(TASK_XML + TASK_TEXTURES)
    while pending:
        batch = sorted(set(pending) - sizes.keys())
        if not batch:
            break
        if len(batch) + len(sizes) > 2000:
            raise ValueError("The task asset dependency count exceeds 2000.")
        found = api.get_paths_info(
            ASSETS_REPO, paths=batch, repo_type="dataset", revision=ASSETS_REVISION
        )
        sizes.update({item.path: item.size for item in found if hasattr(item, "size")})
        if missing := set(batch) - sizes.keys():
            raise FileNotFoundError("Missing pinned task assets: " + ", ".join(sorted(missing)))
        if sum(sizes.values()) > MAX_BYTES:
            raise ValueError("Task asset download exceeds the 64 MiB limit.")
        pending = []
        for name in batch:
            if not name.endswith(".xml"):
                continue
            root = ElementTree.parse(fetch(name)).getroot()
            compiler = root.find("compiler")
            for element in root.iter():
                resource = element.get("file")
                if not resource:
                    continue
                subdirectory = (
                    compiler.get(
                        {"mesh": "meshdir", "texture": "texturedir"}.get(element.tag, ""), ""
                    )
                    if compiler is not None and element.tag != "include"
                    else ""
                )
                relative = normpath(str(PurePosixPath(name).parent / subdirectory / resource))
                if (
                    relative.startswith(("/", "../"))
                    or relative == ".."
                    or any(c in relative for c in "*?[]")
                ):
                    raise ValueError(f"Unsupported external MJCF asset reference: {resource}")
                pending.append(relative)
    return sorted(sizes)


def prepare_assets(allow_download, manifest_path=None):
    from huggingface_hub import snapshot_download, hf_hub_download, HfApi

    api = HfApi()
    if manifest_path:
        source = json.loads(manifest_path.read_text())
        files = source.get("files")
        if (
            source.get("task_name") not in {task.name for task in TASKS.values()}
            or not isinstance(files, list)
            or not 1 <= len(files) <= 2000
        ):
            raise ValueError("A reviewed file list for the selected task is required.")
    elif allow_download:
        files = task_files(
            api,
            lambda name: hf_hub_download(
                ASSETS_REPO,
                name,
                repo_type="dataset",
                revision=ASSETS_REVISION,
                local_dir=assets_dir(),
            ),
        )
    else:
        raise ValueError("Pass --allow-download to discover task dependencies, or provide --manifest.")
    if any(
        not isinstance(name, str)
        or Path(name).is_absolute()
        or ".." in Path(name).parts
        or any(c in name for c in "*?[]")
        for name in files
    ):
        raise ValueError("Only exact relative file paths are allowed.")
    files = sorted(set(files))
    if allow_download:
        info = api.get_paths_info(
            ASSETS_REPO, paths=files, repo_type="dataset", revision=ASSETS_REVISION
        )
        if len(info) != len(files) or any(not hasattr(item, "size") for item in info):
            raise ValueError("Every file size must be verified.")
        if sum(item.size for item in info) > MAX_BYTES:
            raise ValueError("Task asset download exceeds the 64 MiB limit")
    directory = Path(
        snapshot_download(
            ASSETS_REPO,
            repo_type="dataset",
            revision=ASSETS_REVISION,
            allow_patterns=files,
            local_files_only=not allow_download,
            local_dir=assets_dir(),
            max_workers=2,
        )
    )
    from vla_visualizer.adapters.smolvla import file_sha256
    from vla_visualizer.execution.jobs import atomic_json

    manifest = {
        "repo": ASSETS_REPO,
        "revision": ASSETS_REVISION,
        "task_name": TASK_NAME,
        "supported_tasks": [task.name for task in TASKS.values()],
        "files": {name: file_sha256(directory / name) for name in files},
    }
    atomic_json(directory / "phase5_asset_manifest.json", manifest)
    return directory / "phase5_asset_manifest.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, help="Optional reviewed JSON with task_name and exact files."
    )
    parser.add_argument("--allow-download", action="store_true")
    args = parser.parse_args()
    print(prepare_assets(args.allow_download, args.manifest))


if __name__ == "__main__":
    main()
