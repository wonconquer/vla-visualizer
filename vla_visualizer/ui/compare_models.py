"""Learning activities backed by model-specific recordings and existing LIBERO jobs."""

from dataclasses import asdict
from hashlib import sha256
import json

import pandas as pd
import streamlit as st

from vla_visualizer.adapters.smolvla_config import MVP_CHECKPOINT
from vla_visualizer.config import ROOT
from vla_visualizer.data.model_recordings import (
    ACTION_LABELS, DEMONSTRATION, MODELS, VARIATION, load_model_recording,
)
from vla_visualizer.execution.jobs import JobConfig, TERMINAL, read_json
from vla_visualizer.simulation.compatibility import MODEL, REVISION, worker_readiness
from vla_visualizer.simulation.tasks import TASKS, task_spec
from vla_visualizer.ui.learning import REFERENCES, _function_lines, go, notebook
from vla_visualizer.ui.presentation import present

MODEL_DETAILS = {
    "SmolVLA": (
        "Two camera views, an instruction and robot state in the SO100 and LIBERO examples.",
        "A vision-language context conditions an action expert that refines a continuous chunk.",
    ),
    "OpenVLA": (
        "A single scene camera and language in the original 7B LIBERO Spatial policy.",
        "The language model generates seven action token IDs in order. The policy maps bins back to one control vector.",
    ),
    "π₀": (
        "Two camera views, an instruction and eight robot-state values in the π₀ LIBERO checkpoint.",
        "A PaliGemma backbone conditions a separate action expert. Flow integration refines noise into a continuous action chunk.",
    ),
}


def select_model(key):
    state = st.session_state
    state[key] = state.get("course_model", "SmolVLA")

    def save_selection():
        state["course_model"] = state[key]

    model = st.selectbox("Model to explore", tuple(MODEL_DETAILS), key=key, on_change=save_selection)
    inputs, generator = MODEL_DETAILS[model]
    st.write("**Inputs** · " + inputs)
    st.write("**Action generation** · " + generator)
    return model


def open_comparison(model):
    st.session_state["course_model"] = model
    st.session_state["intermediate_activity"] = "Compare VLA models"
    go("Intermediate")


def overview_rollout():
    folder = ROOT / "assets/education/libero_reference"
    record = read_json(folder / "record.json")
    st.markdown(f"**Simulated Franka Panda · LIBERO Spatial task {record['task_id']} · Bowl onto the plate**")
    st.write("**Instruction** · " + record["instruction"].capitalize() + ".")
    before, after = st.columns(2)
    before.image(str(folder / record["frames"][0]["file"]), caption="Before policy actions")
    after.image(
        str(folder / record["frames"][-1]["file"]),
        caption=f"After {record['control_steps']} policy-controlled steps",
    )
    step = record["steps"][0]
    st.write(
        "**First predicted command applied** · "
        + ", ".join(f"{label} {value:+.3f}" for label, value in
                    zip(ACTION_LABELS[:3], step["applied_action"][:3], strict=True))
    )
    st.caption(
        f"Recorded SmolVLA/LIBERO run {record['run_id'][:12]} · "
        "The command uses the LIBERO controller scale. The final scene reflects the whole rollout. "
        + {True: "LIBERO reported task success.", False: "LIBERO reported that the goal was unmet.",
           None: "Task success is unavailable."}[record.get("task_success")]
    )
    with st.expander("Inspect all seven components of the first command"):
        st.table(pd.DataFrame({"Control": ACTION_LABELS, "Controller input": step["applied_action"]}))


def compare_activity(owner, manager, *, advanced=False):
    key = "advanced_models" if advanced else "compare_models"
    st.header("Compare VLA models")
    model = select_model(key)
    st.caption(
        "Compare conditions within one checkpoint first. Camera views, robot state, action "
        "coordinates and scaling differ across policies. SO100 joint targets and LIBERO controller "
        "inputs do not share a numeric scale."
    )
    if model == "SmolVLA":
        st.caption("Recorded inference · SO100 matched instruction pair")
        from vla_visualizer.ui.learning import open_recorded_pair, show_comparison

        prediction = notebook("Predict what might change before revealing the results", key + "_prediction")
        if st.toggle("Reveal measured SmolVLA comparison", key=key + "_reveal"):
            pair = open_recorded_pair()
            show_comparison(pair, key)
            if advanced:
                _interpretation(
                    key + "_smolvla", prediction, model,
                    {"runs": {name: run["manifest"]["run_id"] for name, run in pair.items()}},
                )
        st.button(
            "Open measured SmolVLA pipeline", key=key + "_pipeline",
            on_click=go, args=("Beginner",), kwargs={"focus_pipeline": True},
        )
        st.caption("Live inference · SmolVLA on LIBERO")
        from vla_visualizer.ui.libero_activity import render_instruction_activity

        with st.expander("Run your own LIBERO instruction"):
            render_instruction_activity(owner, manager)
        return

    slug, (checkpoint, revision) = MODELS[model]
    st.caption(f"Recorded inference · {checkpoint} @ {revision[:12]}")
    prediction = notebook("Which part of the output might change when only the wording changes?", key + "_" + model)
    try:
        loaded = load_model_recording(model)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        st.warning("The model recording could not be verified. " + present(str(exc)))
        return
    if loaded is None:
        st.info("Recorded inference for this checkpoint is unavailable. It requires a verified offline GPU capture.")
        with st.expander("See the source observation and proposed instructions"):
            import numpy as np

            with np.load(DEMONSTRATION / "demo.npz", allow_pickle=False) as sample:
                if slug == "openvla":
                    st.image(sample["camera1"], caption="Agent-view source RGB", width=256)
                else:
                    agent, wrist = st.columns(2)
                    agent.image(sample["camera1"], caption="Agent-view source RGB", width=256)
                    wrist.image(sample["camera2"], caption="Wrist source RGB", width=256)
                    st.write("Recorded robot state", sample["state"].tolist())
            demo = read_json(DEMONSTRATION / "demo.json")
            st.write("**Baseline** · " + demo["instruction"])
            st.write("**Variation** · " + VARIATION)
            st.caption("LIBERO demonstration episode 1401, frame 0 · capture inputs before checkpoint preprocessing.")
        st.markdown(f"[Read the {model} paper]({REFERENCES[model]})")
        st.button("Inspect capture requirements", key=key + "_source", on_click=_open_sources, args=(model,))
        return
    folder, recording = loaded
    for panel, (camera, filename) in zip(st.columns(len(recording["inputs"]["images"])),
                                       recording["inputs"]["images"].items(), strict=True):
        panel.image(str(folder / filename), caption=camera + " · fixed recorded input")
    source = recording["input_source"]
    st.caption(f"LIBERO recorded observation · episode {source['episode_index']} · frame {source['frame_index']}")
    if model == "π₀":
        st.write("Recorded robot state", recording["inputs"]["state"])
    case_a, case_b = recording["cases"]
    for panel, case in zip(st.columns(2), (case_a, case_b), strict=True):
        panel.write(case["instruction"])
    if not st.toggle("Reveal recorded outputs", key=key + "_record_" + model):
        return
    if model == "OpenVLA":
        with st.expander("Inspect the model prompts"):
            for case in (case_a, case_b):
                st.code(case["prompt"], language=None)
                st.write("Token IDs supplied to generation", case["prompt_ids"])
        position = st.select_slider("Generated action token position", list(range(1, 8)),
                                    format_func=lambda i: f"{i} · {ACTION_LABELS[i - 1]}", key=key + "_token")
        index = position - 1
        st.table(pd.DataFrame([
            {"Instruction": case["instruction"], "Token ID": case["generated_tokens"][index],
             "Decoded control": case["actions"][index]} for case in (case_a, case_b)
        ]))
        st.write(f"Change in decoded control: {case_b['actions'][index] - case_a['actions'][index]:+.4f}")
        st.caption("Values use the checkpoint's LIBERO decoding scale before simulator-side gripper conversion.")
    else:
        with st.expander("Inspect the valid instruction tokens"):
            for case in (case_a, case_b):
                st.write(case["instruction"], case["instruction_token_ids"])
        iteration = st.slider("Flow inference iteration", 0, 9, key=key + "_flow")
        future = st.slider("Future action index within the chunk", 0, 49, key=key + "_future")
        dimension = st.selectbox("Action component", ACTION_LABELS, key=key + "_dim")
        index = ACTION_LABELS.index(dimension)
        st.caption(f"Flow schedule time at this iteration: {case_a['flow'][iteration]['time']:.3f}")
        st.line_chart(pd.DataFrame({
            "Inference iteration": list(range(10)),
            "Baseline sample": [step["sample"][future][index] for step in case_a["flow"]],
            "Variation sample": [step["sample"][future][index] for step in case_b["flow"]],
        }), x="Inference iteration", y=["Baseline sample", "Variation sample"],
            y_label="Internal normalized value")
        st.write("Shared initial noise at this action index", recording["initial_noise"][future][index])
        st.table(pd.DataFrame([
            {"Instruction": case["instruction"], "Internal sample": case["flow"][iteration]["sample"][future][index],
             "Velocity estimate": case["flow"][iteration]["velocity"][future][index],
             "Final control": case["actions"][future][index]} for case in (case_a, case_b)
        ]))
        st.line_chart(pd.DataFrame({
            "Future action index": list(range(50)),
            "Baseline": [row[index] for row in case_a["actions"]],
            "Variation": [row[index] for row in case_b["actions"]],
        }), x="Future action index", y=["Baseline", "Variation"],
            y_label="Decoded LIBERO control")
        st.write(f"Change in the final command: {case_b['actions'][future][index] - case_a['actions'][future][index]:+.4f}")
        st.caption("Flow iterations are internal computations. The future index orders planned commands. This recording contains no robot execution time.")
    if advanced:
        _interpretation(key + "_" + model, prediction, model, {
            "revision": recording["revision"], "input": source["decoded_data_sha256"],
            "instructions": [case["instruction"] for case in (case_a, case_b)],
        })


def _interpretation(key, prediction, model, references):
    evidence = notebook("Which measured values support your claim?", key + "_evidence")
    claim = notebook("Conclusion supported by the recorded outputs", key + "_claim")
    limit = notebook("What does the comparison leave unanswered?", key + "_limit")
    st.download_button("Download interpretation", json.dumps({
        "model": model, "hypothesis": prediction, "conclusion": claim, "evidence": evidence,
        "limitation": limit, "recording": references,
    }, indent=2), file_name="vla-interpretation.json", mime="application/json", on_click="ignore")


def _open_sources(model):
    st.session_state["model_source_selection"] = model
    go("Developer View")


def developer_sources():
    with st.expander("Model sources and capture provenance"):
        model = st.selectbox("Model provenance", tuple(MODEL_DETAILS), key="model_source_selection")
        st.markdown(f"[Read the {model} paper]({REFERENCES[model]})")
        if model == "SmolVLA":
            st.write(f"SO100 checkpoint · {MVP_CHECKPOINT.repo_id} @ {MVP_CHECKPOINT.revision}")
            st.write(f"LIBERO checkpoint · {MODEL} @ {REVISION}")
            st.write("The SO100 capture uses episode 0, frame 0. Outputs are calibrated joint degrees and gripper percent. The LIBERO rollout uses relative OSC pose and gripper inputs.")
            st.code("vla_visualizer/adapters/smolvla.py\nvla_visualizer/execution/experiment.py\nvla_visualizer/simulation/policy.py")
        else:
            _, (checkpoint, revision) = MODELS[model]
            st.markdown(f"[{checkpoint} at {revision}](https://huggingface.co/{checkpoint}/tree/{revision})")
            st.write("Input source · lerobot/libero @ a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4 · episode 1401, frame 0")
            if model == "OpenVLA":
                st.write("The agent-view RGB uses the evaluator’s JPEG, Lanczos resize and center crop, then the checkpoint processor. Seven decoded components use LIBERO’s checkpoint-specific action scale before the runtime gripper conversion.")
                function = "openvla_inputs"
            else:
                st.write("Agent and wrist RGB are rescaled to [0, 1]. The pinned processors tokenize and normalize eight state values, then decode the final action chunk. Internal flow samples and velocity estimates use the policy’s normalized scale.")
                function = "pi0_inputs"
            st.caption("scripts/capture_compare_models.py · " + function)
            if st.checkbox("Read the capture function", key="read_offline_capture_source"):
                source = (ROOT / "scripts/capture_compare_models.py").read_text()
                st.code(_function_lines(source, function), language="python")
            st.caption("Record validation · vla_visualizer/data/model_recordings.py")
        st.caption("Repository guide: docs/VLA_MODEL_ACTIVITIES.md")


def replan_experiment(owner, manager):
    from vla_visualizer.ui.libero_activity import _use_settings, queue_simulation

    st.header("Does replanning frequency change the outcome?")
    st.caption("Live inference · SmolVLA on LIBERO")
    st.write("Keep the task, instruction, starting seed, checkpoint and control budget fixed. Change only how many commands are applied before the policy observes the scene again.")
    hypothesis = notebook("Your hypothesis", "replan_hypothesis",
                          "More frequent replanning will help the robot reach the goal.")
    task = st.selectbox("Task", list(TASKS), format_func=lambda val: f"Spatial {val} · " + task_spec(val).instruction)
    seed = st.number_input("Starting seed for both runs", min_value=0, max_value=2147483647, value=0)
    configs = [
        JobConfig(kind="simulation", simulation_task_id=task, seed=int(seed), device="cpu",
                  instruction=task_spec(task).instruction, max_steps=100, action_steps=steps, max_seconds=300)
        for steps in (10, 50)
    ]
    state = st.session_state
    check_key = "replan_readiness"
    check = state.get(check_key)
    if st.button("Recheck simulation prerequisites") or check is None or check[0] != task:
        check = state[check_key] = (task, worker_readiness(task))
    blockers = check[1]["start_blockers"]
    if blockers:
        st.warning("Live inference is unavailable. " + present(blockers[0]))
    job = state.get("active_job")
    active = job and manager.status(job, owner)["state"] not in TERMINAL
    for panel, config in zip(st.columns(2), configs, strict=True):
        if panel.button(f"Run with {config.action_steps} actions per plan", disabled=bool(active or blockers)):
            _use_settings(asdict(config))
            queue_simulation(config)
            go("Simulation")
            st.rerun()
    matched = {}
    for row in manager.completed(owner, "simulation"):
        directory = manager.directory(row["run_id"])
        result = directory / "result.json"
        if not result.is_file():
            continue
        cfg = read_json(directory / "config.json")
        if (cfg.get("checkpoint_job") is None and cfg.get("device") == "cpu"
            and cfg.get("simulation_task_id", 0) == task and cfg.get("seed") == seed
            and cfg.get("instruction") == configs[0].instruction and cfg.get("max_steps") == 100
            and cfg.get("max_seconds") == 300 and cfg.get("action_steps") in (10, 50)):
            matched.setdefault(cfg["action_steps"], (row, read_json(result)))

    def initial(entry):
        path = manager.directory(entry[0]["run_id"]) / "frames/initial_scene.png"
        return sha256(path.read_bytes()).hexdigest() if path.is_file() else None

    if len(matched) == 2:
        a, b = matched[10], matched[50]
        frame_a = initial(a)
        if (
            frame_a and frame_a == initial(b) and all(
                (result.get("model"), result.get("revision")) == (MODEL, REVISION)
                and result.get("simulator_integration_success") for _, result in (a, b)
            )
        ):
            st.table(pd.DataFrame([
                {"Actions per plan": n, "Run": row["run_id"],
                 "Task success": {True: "Yes", False: "No", None: "Unavailable"}[result.get("task_success")],
                 "Executed steps": result.get("control_steps"), "Stop reason": result.get("termination")}
                for n, (row, result) in matched.items()
            ]))
        else:
            st.warning("The runs need the same starting frame and verified simulator execution before they can be compared.")
            matched.clear()
    else:
        st.info("Run both settings and return here. A completed rollout can be reopened on the Simulation page.")
    evidence = notebook("What did you observe?", "replan_evidence")
    conclusion = notebook("What conclusion and limitation follow from the results?", "replan_conclusion")
    st.download_button("Download your experiment notes", json.dumps(
        {"hypothesis": hypothesis, "evidence": evidence, "conclusion": conclusion,
         "task": task, "seed": seed, "runs": {n: row["run_id"] for n, (row, _) in matched.items()}},
        indent=2), file_name="vla-replanning-experiment.json", mime="application/json", on_click="ignore")
