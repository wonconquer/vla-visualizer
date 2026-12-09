"""Assign anonymous production and demonstration roles after confirming team size."""

import argparse
import json
from pathlib import Path

TRACKS = [
    (
        "Start Here and Beginner",
        "Write and test definitions and knowledge feedback",
        "Introduce VLA inputs and answer the knowledge check",
    ),
    (
        "Guided comparison",
        "Prepare and verify the matched real recording",
        "Predict, compare tokens and explain dimension-specific differences",
    ),
    (
        "Authored experiment",
        "Verify exact authored text and notebook export",
        "State a hypothesis, run a variation and write a bounded claim",
    ),
    (
        "Developer View",
        "Verify source boundaries and build provenance",
        "Map a stage to code, shape and capture record",
    ),
    (
        "Training and saved checkpoint",
        "Audit gradients, frozen parameters and reconstruction",
        "Show native objective, actual update and saved-checkpoint inference",
    ),
    (
        "Simulation status",
        "Verify real rollout or retain the first failing-stage log",
        "Show genuine linked motion if verified; otherwise state the blocker honestly",
    ),
    (
        "Regression and usability",
        "Run regression checks and inspect browser screenshots",
        "Explain evidence scope and replay without new inference",
    ),
    (
        "Recording and submission",
        "Confirm rubric, edit transitions and inspect the final file",
        "Close with results, limitations and the approved reviewer access route",
    ),
]


def plan(members, seconds=None):
    if not 1 <= members <= 8:
        raise ValueError("Use the confirmed team size, between 1 and 8.")
    return {
        "schema_version": 1,
        "team_size": members,
        "identity_policy": "Use anonymous member numbers in planning; record only the application viewport.",
        "submission_requirements": {
            "confirmed": False,
            "deadline": None,
            "duration_rule": None,
            "filename_rule": None,
            "submission_format": None,
            "reviewer_url": None,
        },
        "rehearsal_budget_seconds": seconds,
        "segments": [
            {
                "sequence": i + 1,
                "member": (i % members) + 1,
                "topic": topic,
                "production_role": production,
                "demo_role": demo,
            }
            for i, (topic, production, demo) in enumerate(TRACKS)
        ],
        "recording_rules": [
            "Application viewport only; no faces, names, account panels, personal paths, Zoom tabs or notifications.",
            "Plan transitions before recording; separate member segments may be stitched together.",
            "Keep real execution progress or label omitted waiting time; educational playback is not inference latency.",
            "Confirm actual final rubric duration, naming and format before recording the submission.",
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--members", type=int, required=True, help="Confirmed number of team members")
    p.add_argument("--rehearsal-seconds", type=int)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = plan(args.members, args.rehearsal_seconds)
    if args.output.exists():
        raise FileExistsError("Preserve the existing plan; choose another output name.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
