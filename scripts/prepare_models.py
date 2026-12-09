"""Prepare only pinned model artifacts for the app workers."""

import argparse
from pathlib import Path


def prepare_models(pair, allow_download, output, *, defer_policy_checksums=False):
    from vla_visualizer.adapters.smolvla import SmolVLAAdapter, file_sha256
    from vla_visualizer.adapters.smolvla_config import (
        BACKBONE, BACKBONE_FILES, BACKBONE_REVISION, CHECKPOINT_FILES, MVP_CHECKPOINT,
    )
    from vla_visualizer.config import cache_dir
    from vla_visualizer.contracts import LoadOptions
    from vla_visualizer.execution.jobs import atomic_json

    model, revision, files = MVP_CHECKPOINT.repo_id, MVP_CHECKPOINT.revision, CHECKPOINT_FILES
    destination_cache = shared_backbone_cache = cache_dir()
    if pair == "simulation":
        from vla_visualizer.simulation.compatibility import MODEL, REVISION, backbone_cache, model_cache

        model, revision, files = MODEL, REVISION, (*CHECKPOINT_FILES, "train_config.json")
        destination_cache = model_cache()
        shared_backbone_cache = backbone_cache()
    records = []
    for repo, pin, names, destination in (
        (model, revision, files, destination_cache),
        (BACKBONE, BACKBONE_REVISION, BACKBONE_FILES, shared_backbone_cache),
    ):
        options = LoadOptions(cache_dir=str(destination), local_files_only=not allow_download)
        path = Path(SmolVLAAdapter._snapshot(repo, pin, names, options))
        verify = not (defer_policy_checksums and repo == model)
        records.append(
            {
                "repo": repo,
                "revision": pin,
                "verification": "SHA-256 recorded" if verify else "Checked during policy loading",
                "files": {
                    name: {
                        "bytes": (path / name).stat().st_size,
                        **({"sha256": file_sha256(path / name)} if verify else {}),
                    }
                    for name in names
                },
            }
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output, records)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair", choices=["baseline", "simulation"])
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("outputs/model_preparation.json"))
    args = parser.parse_args()
    print(prepare_models(args.pair, args.allow_download, args.output))


if __name__ == "__main__":
    main()
