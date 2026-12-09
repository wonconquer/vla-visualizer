"""Check that a rollout can reuse only an owned, completed LIBERO training job."""

from hashlib import sha256
from unittest.mock import patch

import pytest

from vla_visualizer.execution.jobs import JobConfig, JobManager, atomic_json, read_json


@pytest.mark.parametrize(
    ("kind", "state", "owner", "error"),
    [
        ("training", "completed", "student", ValueError),
        ("libero_training", "failed", "student", ValueError),
        ("libero_training", "completed", "other student", PermissionError),
        ("libero_training", "completed", "student", None),
    ],
)
def test_rollout_checkpoint_domain_and_ownership(tmp_path, kind, state, owner, error):
    manager = JobManager(tmp_path)
    job_id = "a" * 32
    parent = manager.directory(job_id)
    parent.mkdir()
    atomic_json(
        parent / "status.json",
        {
            "kind": kind,
            "state": state,
            "run_id": job_id,
            "owner_hash": sha256(owner.encode()).hexdigest(),
        },
    )
    request = JobConfig(kind="simulation", checkpoint_job=job_id, simulation_task_id=1)
    with patch("vla_visualizer.execution.jobs.subprocess.Popen") as start:
        if error:
            with pytest.raises(error):
                manager.submit(request, "student")
            start.assert_not_called()
            assert len(list(tmp_path.glob("*/status.json"))) == 1
        else:
            run = manager.submit(request, "student")
            start.assert_called_once()
            config = read_json(manager.directory(run) / "config.json")
            assert config["libero_checkpoint_dir"] == str(parent)
            assert config["checkpoint_job"] == job_id
            assert config["simulation_task_id"] == 1
