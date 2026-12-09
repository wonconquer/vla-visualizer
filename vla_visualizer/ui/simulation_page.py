"""LIBERO task controls and run-scoped playback."""

import os

import streamlit as st

from vla_visualizer.config import bounded_setting
from vla_visualizer.execution.jobs import JobConfig, TERMINAL
from vla_visualizer.simulation.compatibility import MODEL, worker_readiness
from vla_visualizer.simulation.tasks import resolve_instruction
from vla_visualizer.ui.libero_activity import (
    REPLAN_LABELS, _copy, queue_simulation, render_comparison, task_editor,
)
from vla_visualizer.ui.phase5_diagnostics import render_rollout
from vla_visualizer.ui.presentation import present
from vla_visualizer.ui.workflow import consume_completed, job_feedback, manager


def render_simulation(owner):
    st.title("Simulation")
    st.caption(
        "Apply and Analyze · Follow a prediction from the policy to the robot and the updated scene."
    )
    state = st.session_state
    jobs = manager()
    pending = state.get("simulation_pending")
    if pending is not None:
        if not state.get("simulation_launch_ready"):
            # Finish a full run without registering old media before launching the worker.
            state["simulation_launch_ready"] = True
            st.info("Closing replay and preparing the new simulation.")
            st.rerun()
        state.pop("simulation_pending", None)
        state.pop("simulation_launch_ready", None)
        try:
            state["active_job"] = jobs.submit(pending, owner)
        except (ValueError, RuntimeError, OSError) as exc:
            st.error(present(str(exc)))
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
                queue_simulation(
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
                    )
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
        if active:
            if not status.get("progress", {}).get("latest_scene"):
                st.info("The current run is preparing its first simulator scene.")
            return
        _render_saved_runs(jobs, owner, bool(blockers))


def _render_saved_runs(jobs, owner, blocked):
    from vla_visualizer.ui.simulation_reference import render_reference

    state = st.session_state
    deleted = state.pop("simulation_deleted", None)
    if deleted is not None:
        st.success(f"Deleted run {deleted[0]}. Reclaimed {deleted[1]:,} bytes of allocated file storage.")
    rows = jobs.saved_simulations(owner)
    choices = {row["run_id"]: row for row in rows}
    current = state.get("simulation_open_run")
    requested = state.pop("libero_open_replay", None)
    if requested in choices and choices[requested]["has_replay"]:
        state["simulation_open_run"] = current = requested
        state["simulation_saved_choice"] = requested
    if current not in choices:
        state.pop("simulation_open_run", None)
        current = None

    if state.get("simulation_saved_choice") not in choices:
        state.pop("simulation_saved_choice", None)
    if choices:
        selected = st.selectbox(
            "Saved simulator runs",
            list(choices),
            key="simulation_saved_choice",
            format_func=lambda run: f"{run} · Task {choices[run]['task']} · "
            + choices[run]["state"].replace("_", " "),
        )
        if state.get("simulation_delete_run") != selected:
            state.pop("simulation_delete_run", None)
        row = choices[selected]
        outcome = row.get("rollout_termination") or row["state"]
        st.caption("Stop reason: " + outcome.replace("_", " "))
        if not row["has_replay"]:
            st.info("This run ended before saving a simulator frame or replay.")
        open_button, delete_button = st.columns(2)
        if open_button.button("Open replay", key="open_simulation_replay", disabled=not row["has_replay"]):
            state["simulation_open_run"] = current = selected
            state.pop("simulation_reference_open", None)
        if delete_button.button("Delete saved run", key="delete_simulation_replay"):
            state["simulation_delete_run"] = selected
        if state.get("simulation_delete_run") == selected:
            st.warning(f"Permanently delete simulation run {selected} and its saved files?")
            confirm, cancel = st.columns(2)
            if confirm.button("Confirm deletion", key=f"confirm_simulation_delete_{selected}"):
                try:
                    recovered = jobs.delete_saved_simulation(selected, owner)
                except (ValueError, RuntimeError, OSError) as exc:
                    st.error(present(str(exc)))
                else:
                    for key in ("active_job", "education_loaded_job", "simulation_open_run", "simulation_delete_run"):
                        if state.get(key) == selected:
                            state.pop(key)
                    for key in (f"frame_{selected}", f"request_{selected}", f"compare_{selected}"):
                        state.pop(key, None)
                    state["simulation_deleted"] = (selected, recovered)
                    st.rerun()
            if cancel.button("Cancel deletion", key="cancel_simulation_delete"):
                state.pop("simulation_delete_run", None)
                st.rerun()
    else:
        st.info("There are no saved simulation runs in this session.")

    if current:
        if st.button("Close replay", key="close_simulation_replay"):
            state.pop("simulation_open_run", None)
            st.rerun()
        try:
            record = render_rollout(jobs.directory(current))
            completed = [row for row in rows if row["state"] == "completed" and row["has_replay"]]
            if record and choices[current]["state"] == "completed":
                render_comparison(owner, jobs, current, record, completed, blocked)
        except FileNotFoundError:
            state.pop("simulation_open_run", None)
            st.info("That replay is no longer available.")
        return

    if state.get("simulation_reference_open"):
        if st.button("Close recorded example", key="close_libero_reference"):
            state.pop("simulation_reference_open", None)
            st.rerun()
        render_reference(expanded=True)
    elif st.button("Open recorded example", key="open_libero_reference"):
        state["simulation_reference_open"] = True
        st.rerun()
