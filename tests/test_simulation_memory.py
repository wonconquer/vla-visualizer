"""Exercise the small-host memory guard and texture derivation without a simulator."""
from pathlib import Path

from PIL import Image

from vla_visualizer.execution.memory import container_memory_files, memory_pressure
from vla_visualizer.simulation.cpu_runtime import prepare_scene_assets


def test_render_assets_keep_source_and_geometry(tmp_path):
    source, rendered = tmp_path / "raw", tmp_path / "render"
    source.mkdir()
    Image.new("RGB", (2048, 1024)).save(source / "bowl.png")
    (source / "bowl.obj").write_bytes(b"original mesh")
    result = prepare_scene_assets(source, rendered, {"files": {"bowl.png": "", "bowl.obj": ""}})
    assert result["bowl.png"]["render_size"] == (256, 128)
    with Image.open(source / "bowl.png") as image:
        assert image.size == (2048, 1024)
    assert (rendered / "bowl.obj").read_bytes() == b"original mesh"


def test_container_parent_budget_excludes_reclaimable_pages(tmp_path):
    mount = tmp_path / "cgroup"
    mount.mkdir()
    membership = tmp_path / "members"
    membership.write_text("0::/app/deeper\n")
    mib = 1024**2
    (mount / "memory.max").write_text(str(2400 * mib))
    (mount / "memory.current").write_text(str(2380 * mib))
    (mount / "memory.stat").write_text(f"inactive_file {256 * mib}\n")
    budgets = container_memory_files(mount, membership)
    assert len(budgets) == 1
    assert not memory_pressure(budgets)
    (mount / "memory.stat").write_text("inactive_file 0\n")
    assert memory_pressure(budgets)["container_limit_bytes"] == 2400 * mib
    (mount / "memory.max").write_text("max")
    assert container_memory_files(mount, membership) == []


def test_v1_budget_and_absent_mount(tmp_path):
    mount = tmp_path / "memory"
    mount.mkdir()
    membership = tmp_path / "members"
    membership.write_text("6:memory:/\n")
    for name, value in {"memory.limit_in_bytes": 500000000, "memory.usage_in_bytes": 499000000,
                        "memory.stat": "total_inactive_file 0"}.items():
        (mount / name).write_text(str(value))
    assert memory_pressure(container_memory_files(tmp_path, membership))
    assert not container_memory_files(Path("/not-a-mounted-cgroup"), membership)


def test_memory_limit_stops_worker_and_keeps_recorded_pages(tmp_path, monkeypatch):
    """Exercise the production supervisor with a bounded allocation instead of LIBERO."""
    import signal
    import time

    from streamlit.testing.v1 import AppTest

    from vla_visualizer.config import ROOT
    from vla_visualizer.execution.jobs import JobManager, read_json
    from vla_visualizer.ui import simulation_page, workflow

    manager = JobManager(tmp_path / "jobs")
    monkeypatch.setattr(workflow, "manager", lambda: manager)
    monkeypatch.setattr(simulation_page, "manager", lambda: manager)
    monkeypatch.setenv("VLA_MAX_RSS_MB", "256")
    monkeypatch.setenv("VLA_SIM_CPU_PROFILE", "compact")
    worker = tmp_path / "allocation-worker"
    worker.write_text(
        "#!/usr/bin/env python3\n"
        "import os, pathlib, sys, time\n"
        "root = pathlib.Path(sys.argv[-1])\n"
        "(root / 'test-scratch-path').write_text(os.environ['VLA_SIM_TEMP_DIR'])\n"
        "block = bytearray(288 * 1024**2)\n"
        "for index in range(0, len(block), 4096):\n"
        "    block[index] = 1\n"
        "time.sleep(10)\n"
    )
    worker.chmod(0o700)
    monkeypatch.setenv("VLA_SIM_PYTHON", str(worker))
    monkeypatch.setattr(
        simulation_page, "worker_readiness", lambda: {"start_blockers": []}
    )
    app = AppTest.from_file(ROOT / "app.py", default_timeout=30).run()
    app.radio(key="_learning_page").set_value("Simulation").run()
    app.button(key="start_simulation").click().run()
    job = app.session_state["active_job"]
    directory = manager.directory(job)
    request = read_json(directory / "config.json")
    assert (request["seed"], request["max_steps"], request["action_steps"]) == (0, 100, 50)
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        status = read_json(directory / "status.json")
        if status["state"] not in {"starting", "running"}:
            break
        time.sleep(0.1)
    assert status["state"] == "resource_limit", status
    assert status["returncode"] == -signal.SIGKILL
    assert status["control_steps"] == status["policy_requests"] == 0
    assert status["task_success"] is None and not status["video_saved"]
    peak = status["peak_group_rss_kib_sampled"]
    assert peak > 256 * 1024
    assert status["peak_launcher_stack_rss_kib_sampled"] > peak
    assert status["worker_limit_mib"] == 256
    assert read_json(directory / "resource_limit.json")["phase"] == "memory"
    assert not Path((directory / "test-scratch-path").read_text()).exists()

    app.run()
    assert not app.exception
    assert any("reached the memory budget" in node.value for node in app.warning)
    assert status["remaining_live_worker_pids"] == []
    assert not app.get("video")
    app.button(key="open_libero_reference").click().run()
    assert app.get("video") and app.select_slider(key="example_libero_step")
    app.radio(key="_learning_page").set_value("Overview").run()
    assert not app.exception and app.title
    app.radio(key="_learning_page").set_value("Simulation").run()
    assert not app.exception and app.get("video")
    assert len(list(manager.root.glob("*/status.json"))) == 1
