"""Learner controls shared by the LIBERO instruction, training and rollout activities."""

import streamlit as st

from vla_visualizer.execution.jobs import JobConfig, TERMINAL, read_json
from vla_visualizer.simulation.compatibility import MODEL
from vla_visualizer.simulation.tasks import TASKS, resolve_instruction, task_spec
from vla_visualizer.ui.learning import go
from vla_visualizer.ui.presentation import present


REPLAN_LABELS = {
    1: "Every action",
    5: "Every 5 actions",
    10: "Frequent replanning · 10 actions",
    50: "Fast demo · 50 actions",
}


def _run_settings(manager, job):
    config = read_json(manager.directory(job) / "config.json")
    task_id = config.get("simulation_task_id", 0)
    return {
        "simulation_task_id": task_id,
        "instruction": resolve_instruction(task_id, config.get("instruction")),
        "seed": config["seed"],
        "device": config["device"],
        "action_steps": config["action_steps"],
        "max_steps": config["max_steps"],
        "max_seconds": config["max_seconds"],
        "checkpoint_job": config.get("checkpoint_job"),
    }


def _use_settings(config):
    st.session_state.update(
        libero_task_id=config["simulation_task_id"],
        libero_instruction=config["instruction"],
        libero_seed=config["seed"],
        libero_checkpoint=config["checkpoint_job"],
        libero_replan=config["action_steps"],
        libero_max_steps=config["max_steps"],
        worker_seconds=config["max_seconds"],
        worker_device=config["device"],
    )


def task_editor(location, checkpoints):
    state = st.session_state
    task_key = f"_{location}_libero_task"
    text_key = f"_{location}_libero_instruction"
    seed_key = f"_{location}_libero_seed"
    policy_key = f"_{location}_libero_policy"
    state[task_key] = state.get("libero_task_id", 0)

    def change_task():
        state["libero_task_id"] = state[task_key]
        state["libero_instruction"] = task_spec(state[task_key]).instruction

    task_id = st.selectbox(
        "LIBERO Spatial task",
        list(TASKS),
        key=task_key,
        format_func=lambda value: f"Task {value} · {task_spec(value).instruction.capitalize()}",
        on_change=change_task,
    )
    goal = task_spec(task_id).instruction
    st.write("**Task goal**", goal.capitalize() + ".")
    st.caption(
        "LIBERO checks this goal against the final scene. You can change the words that the policy receives."
    )
    state[text_key] = state.get("libero_instruction", goal)
    instruction = st.text_input(
        "Your instruction",
        key=text_key,
        max_chars=256,
        on_change=_copy,
        args=(text_key, "libero_instruction"),
        help="Use up to 160 printable characters for a rollout. You can shorten longer wording copied from an SO100 run.",
    )
    state[seed_key] = state.get("libero_seed", state.get("worker_seed", 0))
    seed = st.number_input(
        "Policy and environment seed",
        min_value=0,
        max_value=2147483647,
        key=seed_key,
        on_change=_copy,
        args=(seed_key, "libero_seed"),
        help="Reuse the seed and task to compare wording or checkpoints with a matched start.",
    )
    checkpoint = state.get("libero_checkpoint")
    state[policy_key] = checkpoint if checkpoint in checkpoints else MODEL

    def change_checkpoint():
        selected = state[policy_key]
        state["libero_checkpoint"] = None if selected == MODEL else selected

    # Streamlit reserves None for an empty selection; use the model ID in the widget.
    selected = st.selectbox(
        "Policy checkpoint",
        [MODEL, *checkpoints],
        key=policy_key,
        format_func=lambda value: "Pretrained SmolVLA · LIBERO"
        if value == MODEL
        else f"My LIBERO checkpoint · {value[:12]}",
        on_change=change_checkpoint,
    )
    return {
        "simulation_task_id": task_id,
        "instruction": instruction,
        "seed": int(seed),
        "checkpoint_job": None if selected == MODEL else selected,
    }


def _copy(widget, persistent):
    st.session_state[persistent] = st.session_state[widget]


def _view_saved_run(job):
    st.session_state["libero_open_replay"] = job
    go("Simulation")


def queue_simulation(config):
    state = st.session_state
    for key in ("simulation_open_run", "simulation_reference_open", "libero_open_replay", "simulation_delete_run"):
        state.pop(key, None)
    state["simulation_pending"] = config
    state["simulation_launch_ready"] = False


def _start_in_simulation():
    st.session_state["libero_replan"] = st.session_state["intermediate_libero_replan"]
    st.session_state["libero_run_requested"] = True
    go("Simulation")


def _copy_so100_wording(owner, manager):
    sources = {}
    for row in manager.completed(owner):
        if row["kind"] not in {"baseline", "experiment"}:
            continue
        config = read_json(manager.directory(row["run_id"]) / "config.json")
        field = "comparison_instruction" if row["kind"] == "experiment" else "instruction"
        text = config.get(field)
        if isinstance(text, str) and text:
            sources[row["run_id"]] = (row["kind"], text)
    if not sources:
        return
    with st.expander("Adapt wording from my SO100 inference"):
        job = st.selectbox(
            "SO100 wording source",
            list(sources),
            format_func=lambda value: (
                "Experiment variation" if sources[value][0] == "experiment" else "Inference"
            )
            + " · "
            + value[:12],
        )
        text = sources[job][1]
        st.write("Submitted wording", text)
        st.caption(
            "Copy the words into the instruction field and adapt them to the LIBERO scene. "
            "The simulator will predict fresh actions using the selected Panda task and LIBERO policy."
        )
        st.button(
            "Copy wording to my LIBERO instruction",
            key="libero_copy_so100",
            on_click=st.session_state.update,
            args=({"libero_instruction": text},),
        )


def render_instruction_activity(owner, manager):
    st.subheader("Test an instruction on a simulated robot")
    st.write(
        "Choose a LIBERO task and describe how to reach its goal. SmolVLA will observe "
        "the simulated Panda and predict new actions from its cameras and robot state."
    )
    st.caption(
        "The SO100 activity uses recorded observations from a different robot. This activity runs the LIBERO policy on the Panda’s live observations."
    )
    _copy_so100_wording(owner, manager)
    runs = [row["run_id"] for row in manager.completed(owner, "simulation")]
    if runs:
        with st.expander("Reuse a saved LIBERO run"):
            job = st.selectbox("Saved LIBERO run", runs, format_func=lambda value: value[:12])
            saved = _run_settings(manager, job)
            st.write("Recorded instruction", saved["instruction"])
            st.caption(
                f"Task {saved['simulation_task_id']} · seed {saved['seed']} · replan after {saved['action_steps']} actions"
            )
            st.button("Use these run settings", on_click=_use_settings, args=(saved,))
            st.button(
                "Inspect the saved inference and actions", on_click=_view_saved_run, args=(job,)
            )
    checkpoints = [row["run_id"] for row in manager.completed(owner, "libero_training")]
    draft = task_editor("intermediate", checkpoints)
    st.session_state["intermediate_libero_replan"] = st.session_state.get("libero_replan", 50)
    st.selectbox(
        "Actions executed before replanning",
        list(REPLAN_LABELS),
        key="intermediate_libero_replan",
        format_func=REPLAN_LABELS.get,
        on_change=_copy,
        args=("intermediate_libero_replan", "libero_replan"),
        help="A longer interval needs fewer policy calls. The robot also waits longer before it can react to changes.",
    )
    try:
        resolve_instruction(draft["simulation_task_id"], draft["instruction"])
    except ValueError as exc:
        st.warning(str(exc))
        return
    st.button("Run in Simulation", on_click=_start_in_simulation, key="intermediate_libero_run")


def _open_training_result(job):
    st.session_state["libero_checkpoint"] = job
    go("Simulation")


def render_training_activity(owner, manager, status, feedback):
    st.title("Train a LIBERO action projection")
    st.write(
        "Update the LIBERO policy’s output projection on one demonstration. Then run "
        "your checkpoint and the pretrained policy on the same task to compare their behavior."
    )
    st.caption(
        f"Base policy: {MODEL}. This exercise reuses saved model features and keeps the rest of the policy frozen."
    )
    steps = st.selectbox("Training updates", [1, 2, 3], index=1, key="libero_training_steps")
    active = status and status["state"] not in TERMINAL
    if st.button("Train LIBERO checkpoint", disabled=bool(active), key="train_libero_checkpoint"):
        try:
            st.session_state["active_job"] = manager.submit(
                JobConfig(kind="libero_training", training_steps=steps, batch_size=1, device="cpu"),
                owner,
            )
            st.rerun()
        except (OSError, ValueError, RuntimeError, PermissionError) as exc:
            st.error(present(str(exc)))
    if status and (status["kind"] == "libero_training" or active):
        feedback(status["run_id"], owner, refresh_terminal=True)
    jobs = [row["run_id"] for row in manager.completed(owner, "libero_training")]
    if not jobs:
        return
    job = st.selectbox("My trained LIBERO checkpoints", jobs, format_func=lambda value: value[:12])
    result = read_json(manager.directory(job) / "result.json")
    st.write("**Training demonstration**", result["training_sample_instruction"])
    panels = st.columns(2)
    panels[0].metric("Loss before training", f"{result['initial_loss']:.5f}")
    panels[1].metric("Loss after training", f"{result['final_loss']:.5f}")
    st.caption(
        "These losses describe the training sample. Use a simulator rollout to measure task completion."
    )
    st.button(
        "Use this checkpoint in Simulation",
        key="libero_training_to_sim",
        on_click=_open_training_result,
        args=(job,),
    )


def render_comparison(owner, manager, selected, record, completed, busy):
    """Compare completed session-owned runs using small reports and the actual initial image."""
    import hashlib

    config = _run_settings(manager, selected)
    selected_checkpoint = config.pop("checkpoint_job")
    directory = manager.directory(selected)
    initial = directory / "frames/initial_scene.png"
    if not initial.is_file():
        return
    identity = (record.get("model"), record.get("revision"))
    initial_digest = hashlib.sha256(initial.read_bytes()).digest()
    pairs = []
    for row in completed:
        job = row["run_id"]
        if job == selected:
            continue
        candidate = _run_settings(manager, job)
        checkpoint = candidate.pop("checkpoint_job")
        if bool(checkpoint) == bool(selected_checkpoint) or candidate != config:
            continue
        other = manager.directory(job)
        other_initial = other / "frames/initial_scene.png"
        if (
            not other_initial.is_file()
            or hashlib.sha256(other_initial.read_bytes()).digest() != initial_digest
        ):
            continue
        outcome = read_json(other / "result.json")
        metadata = outcome
        if not metadata.get("revision") and (other / "preflight.json").is_file():
            metadata = read_json(other / "preflight.json")
        if not all(identity) or (metadata.get("model"), metadata.get("revision")) != identity:
            continue
        pairs.append((row, outcome, checkpoint))
    if not selected_checkpoint and not pairs:
        return

    st.subheader("Compare policies on the same task")
    st.caption(
        "Compare the same task, wording, seed and rollout settings. A matched pair must also share its base model revision and initial camera frame."
    )
    if not pairs:
        st.info(
            "Run the pretrained policy with the settings from this checkpoint run to measure its baseline."
        )
        if st.button(
            "Run matching pretrained policy", key=f"libero_baseline_{selected}", disabled=busy
        ):
            try:
                queue_simulation(JobConfig(kind="simulation", **config))
                st.rerun()
            except (OSError, ValueError, RuntimeError, PermissionError) as exc:
                st.error(present(str(exc)))
        return

    pair_id = st.selectbox(
        "Matched comparison run",
        [item[0]["run_id"] for item in pairs],
        format_func=lambda value: value[:12],
        key=f"compare_{selected}",
    )
    row, outcome, checkpoint = next(item for item in pairs if item[0]["run_id"] == pair_id)
    selected_row = next(item for item in completed if item["run_id"] == selected)
    results = [(selected_row, record, selected_checkpoint), (row, outcome, checkpoint)]
    for panel, (status, result, source) in zip(
        st.columns(2), sorted(results, key=lambda entry: bool(entry[2]))
    ):
        panel.write("**My trained checkpoint**" if source else "**Pretrained policy**")
        success = result.get("task_success")
        panel.metric(
            "Task outcome", {True: "Success", False: "Not successful", None: "Unavailable"}[success]
        )
        panel.caption(f"Run {status['run_id'][:12]} · {result['termination'].replace('_', ' ')}")
        if "control_steps" in result:
            panel.caption(f"Executed controls {result['control_steps']}")
        if status.get("wall_seconds") is not None:
            panel.caption(f"Job wall time {status['wall_seconds']:.1f} s")
