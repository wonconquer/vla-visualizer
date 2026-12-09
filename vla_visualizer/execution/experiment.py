"""Two actual inferences in one bounded worker, with the same load/seed/input contract."""

from vla_visualizer.adapters.education_catalog import CANONICAL_INSTRUCTION
from vla_visualizer.execution.jobs import atomic_json, read_json
from vla_visualizer.inference.comparison import compare_runs


def execute(directory, config, baseline, progress):
    captures = {}
    for label, instruction in [
        ("baseline", CANONICAL_INSTRUCTION),
        ("variation", config["comparison_instruction"]),
    ]:
        progress(directory, "Running matched " + label, completed_inferences=len(captures))
        child = directory / label
        child.mkdir()
        options = {
            **config,
            "kind": "baseline",
            "instruction": instruction,
            "comparison_instruction": None,
            "parent_job_run_id": directory.name,
        }
        atomic_json(child / "config.json", options)
        baseline(child, options)
        captures[label] = read_json(child / "replay.json")
    summary = compare_runs(captures["baseline"], captures["variation"])
    result = {
        "schema_version": 1,
        "job_run_id": directory.name,
        "comparison": summary,
        "replays": {"baseline": "baseline/replay.json", "variation": "variation/replay.json"},
    }
    atomic_json(directory / "result.json", result)
    atomic_json(
        directory / "links.json",
        {
            "job_run_id": directory.name,
            "capture_ids": {label: r["manifest"]["run_id"] for label, r in captures.items()},
            "replays": result["replays"],
        },
    )
    progress(
        directory,
        "Matched experiment completed",
        inference_requests=2,
        simulator_steps=0,
        task_success=None,
    )
