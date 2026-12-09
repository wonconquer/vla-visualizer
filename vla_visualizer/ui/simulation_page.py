"""LIBERO task controls and run-scoped playback."""

import os

import streamlit as st

from vla_visualizer.config import bounded_setting
from vla_visualizer.execution.jobs import JobConfig, TERMINAL
from vla_visualizer.simulation.compatibility import MODEL, worker_readiness
from vla_visualizer.simulation.tasks import resolve_instruction
from vla_visualizer.ui.libero_activity import REPLAN_LABELS, _copy, render_comparison, task_editor
from vla_visualizer.ui.phase5_diagnostics import render_rollout
from vla_visualizer.ui.presentation import present
from vla_visualizer.ui.workflow import consume_completed, job_feedback, manager


def render_simulation(owner):
    st.title("Simulation")
    st.caption(
        "Apply and Analyze · Follow a prediction from the policy to the robot and the updated scene."
    )
    controls, scene = st.columns([1, 2.3])
    status = consume_completed(owner)
    with controls.container(border=True):
        st.subheader("LIBERO Spatial", anchor=False)
        checkpoints = [row["run_id"] for row in manager().completed(owner, "libero_training")]
        draft = task_editor("simulation", checkpoints)
        task_id = draft["simulation_task_id"]
        try:
            draft["instruction"] = resolve_instruction(task_id, draft["instruction"])
            valid_instruction = True
        except ValueError as exc:
            valid_instruction = False
            st.warning(str(exc))
        st.caption("Policy: " + MODEL)
        if (
            st.session_state.get("worker_device", "cpu") == "cpu"
            and os.getenv("VLA_SIM_CPU_PROFILE", "compact") == "compact"
        ):
            st.caption(
                "Live CPU runs use the checkpoint’s native precision and smaller surface textures. "
                "Both cameras supply 256 × 256 observations."
            )
        report = st.session_state.get("simulation_readiness")
        run, check = st.columns([1.5, 1])
        terminal_run = (
            status["run_id"]
            if status and status["kind"] == "simulation" and status["state"] in TERMINAL
            else None
        )
        refresh = terminal_run and st.session_state.get("simulation_checked_run") != terminal_run
        task_changed = st.session_state.get("simulation_checked_task", 0) != task_id
        if check.button("Recheck", key="recheck_simulation") or report is None or refresh or task_changed:
            report = st.session_state["simulation_readiness"] = (
                worker_readiness(task_id) if task_id else worker_readiness()
            )
            st.session_state["simulation_checked_task"] = task_id
            st.session_state["simulation_checked_run"] = terminal_run
        blockers = report["start_blockers"]
        needs_files = bool(report.get("asset_blockers") or report.get("model_blockers"))
        if blockers:
            st.warning(
                "The worker is missing required simulator packages."
                if report.get("package_blockers")
                else present(blockers[0])
            )
            with st.expander("Package and asset diagnostics"):
                for blocker in blockers:
                    st.write(present(blocker))
                st.caption("After preparing the simulation worker, select Recheck.")
        elif needs_files:
            st.info("The first run prepares the pinned files and checks headless rendering. Later runs reuse the cache.")
        else:
            st.success("Prerequisites present. Run simulation to verify execution.")
        st.caption(
            "This task uses a simulated Panda arm. Beginner uses recorded SO100 observations."
        )
        active = status and status["state"] not in TERMINAL
        requested = st.session_state.pop("libero_run_requested", False)
        if requested and active:
            st.info("Your instructions are ready. Select Run simulation after the active job finishes.")
        replan = st.session_state.get("libero_replan", st.session_state.get("worker_action_steps", 50))
        max_steps = st.session_state.get("libero_max_steps", st.session_state.get("worker_sim_steps", 100))
        can_run = valid_instruction and not (blockers or active)
        if run.button(
            "Run simulation",
            key="start_simulation",
            type="primary",
            disabled=not can_run,
        ) or (requested and can_run):
            try:
                st.session_state["active_job"] = manager().submit(
                    JobConfig(
                        kind="simulation",
                        device=st.session_state.get("worker_device", "cpu"),
                        **draft,
                        max_seconds=st.session_state.get(
                            "worker_seconds",
                            min(600 if needs_files else 300, bounded_setting("VLA_MAX_SECONDS", 900, 10, 1800)),
                        ),
                        max_steps=max_steps,
                        action_steps=replan,
                    ),
                    owner,
                )
                st.rerun()
            except (ValueError, RuntimeError, OSError) as exc:
                st.error(present(str(exc)))
        with st.expander("Rollout settings"):
            st.session_state["worker_sim_steps"] = max_steps
            st.slider(
                "Maximum simulator control steps", 1, 280, key="worker_sim_steps",
                on_change=_copy, args=("worker_sim_steps", "libero_max_steps"),
            )
            st.session_state["worker_action_steps"] = replan
            st.selectbox(
                "Actions executed before replanning",
                list(REPLAN_LABELS), format_func=REPLAN_LABELS.get,
                on_change=_copy, args=("worker_action_steps", "libero_replan"),
                help="SmolVLA observes the scene again after this many actions. Longer intervals use fewer policy calls.",
                key="worker_action_steps",
            )
        with st.expander("Worker readiness details"):
            st.json(present(report), expanded=False)
    with scene.container(border=True):
        st.subheader("Simulator scene")
        if status and (status["kind"] == "simulation" or status["state"] not in TERMINAL):
            job_feedback(status["run_id"], owner, refresh_terminal=True)
        completed = manager().completed(owner, "simulation")
        choices = [
            row["run_id"]
            for row in completed
            if (manager().directory(row["run_id"]) / "rollout.json").is_file()
        ]
        latest = status and status["kind"] == "simulation" and status["state"] in TERMINAL
        if latest:
            job = status["run_id"]
            directory = manager().directory(job)
            if (directory / "rollout.json").is_file():
                choices = list(dict.fromkeys([job, *choices]))
                if st.session_state.get("simulation_presented_job") != job:
                    st.session_state["simulation_replay"] = job
                    st.session_state["simulation_presented_job"] = job
            elif status["state"] != "completed":
                initial = next((directory / name for name in ("frames/initial_scene.png", "verified_reset/first_scene.png")
                                if (directory / name).is_file()), None)
                if initial:
                    st.image(
                        str(initial),
                        caption=f"Verified initial scene for run {job[:12]} · before any policy action",
                        width="stretch",
                    )
        if not choices:
            from vla_visualizer.ui.simulation_reference import render_reference

            if latest and status["state"] != "completed":
                if initial is None:
                    st.info("This run ended before saving a simulator frame.")
                render_reference(expanded=True)
                return
            if not active and render_reference(expanded=True):
                return
            st.info(
                "A genuine LIBERO scene will appear here when the simulator renders its first frame."
            )
            scene_placeholder = """<div role="img" aria-label="Simulator viewer awaiting a rendered frame"
                style="min-height:18rem;display:grid;place-content:center;border-radius:.6rem;
                border:1px dashed #9aafb9;background:#eef4f7;color:#476477">No simulator frame available</div>"""
            st.markdown(scene_placeholder, unsafe_allow_html=True)
            return
        requested_replay = st.session_state.pop("libero_open_replay", None)
        if requested_replay in choices:
            st.session_state["simulation_replay"] = requested_replay
        if st.session_state.get("simulation_replay") not in choices:
            st.session_state["simulation_replay"] = choices[0]
        selected = st.selectbox(
            "Saved simulator runs",
            choices,
            key="simulation_replay",
            format_func=lambda value: "Run " + value[:12],
        )
        record = render_rollout(manager().directory(selected))
        if record and selected in {row["run_id"] for row in completed}:
            render_comparison(owner, manager(), selected, record, completed, bool(active or blockers))
