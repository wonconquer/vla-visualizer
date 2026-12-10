"""Learner activities built on existing capture, replay and bounded worker contracts."""

from dataclasses import asdict
from hashlib import sha256
from html import escape
import ast
import base64
import json
import uuid

import pandas as pd
import streamlit as st

from vla_visualizer.adapters.education_catalog import CANONICAL_INSTRUCTION, validate_instruction
from vla_visualizer.config import ROOT, sample_path
from vla_visualizer.execution.jobs import JobConfig, TERMINAL, read_json
from vla_visualizer.inference.comparison import compare_runs
from vla_visualizer.inference.observations import read_observation
from vla_visualizer.inference.replay import language_rows, load_run, state_rows
from vla_visualizer.ui.learning_style import masthead
from vla_visualizer.ui.presentation import present

PAGES = ["Overview", "Beginner", "Intermediate", "Advanced", "Simulation", "Developer View"]
GUIDED_INSTRUCTION = "Place the cube into the box."
REFERENCES = {
    "SmolVLA": "https://arxiv.org/abs/2506.01844",
    "OpenVLA": "https://proceedings.mlr.press/v270/kim25c.html",
    "π₀": "https://arxiv.org/abs/2410.24164",
    "Learning taxonomy": "https://doi.org/10.1207/s15430421tip4104_2",
}


def go(page, *, focus_pipeline=False):
    st.session_state["learning_page"] = page
    st.session_state["focus_pipeline"] = focus_pipeline
    st.session_state["edu_playing"] = False


def navigation():
    masthead()
    state = st.session_state
    if state.get("learning_page") not in PAGES:
        go("Overview")
    state["_learning_page"] = state["learning_page"]

    def selected():
        go(state["_learning_page"])

    st.radio(
        "Learning pages",
        PAGES,
        key="_learning_page",
        horizontal=True,
        label_visibility="collapsed",
        on_change=selected,
    )
    return state["learning_page"]


def notebook(label, key, default="", multiline=True):
    name = "notebook_" + key
    st.session_state.setdefault(name, default)
    widget = "_" + name
    st.session_state[widget] = st.session_state[name]

    def save():
        st.session_state[name] = st.session_state[widget]

    if multiline:
        return st.text_area(label, key=widget, on_change=save, max_chars=1200, height=100)
    return st.text_input(label, key=widget, on_change=save, max_chars=256)


def next_page(page):
    st.button("Continue to " + page, key="continue_" + page, on_click=go, args=(page,))


@st.cache_data(show_spinner=False)
def _lesson_capture():
    """Read the matched cameras, starting state and predicted targets from one verified run."""
    from vla_visualizer.ui.workflow import recorded_loop

    run = recorded_loop().read()
    capture = run["capture"]
    provenance = capture["metadata"]["observation_provenance"]
    return {
        "images": {
            camera.rsplit(".", 1)[-1]: base64.b64decode(record["png_base64"])
            for camera, record in run["images"].items()
        },
        "instruction": run["manifest"]["instruction"],
        "frame": f"SO100 · episode {provenance['episode_index']}, frame {provenance['frame_index']}",
        "state": state_rows(capture, run["view_spec"]),
        "actions": capture["actions"],
    }


def introduction():
    from vla_visualizer.ui.compare_models import overview_rollout

    with st.container(key="overview_hero"):
        welcome, preview = st.columns([0.85, 1.65], gap="large", vertical_alignment="center")
        with welcome:
            st.title("How does a robot know what to do?")
            st.markdown(
                "A **vision-language-action (VLA) model** connects what a robot sees with "
                "what you ask it to do. It predicts the movements that could carry out the goal."
            )
            st.write(
                "A fixed script needs a predefined target. When several objects are in view, "
                "a VLA can use the instruction to identify which one to move and where it belongs. "
                "Students can trace that decision from the camera to robot control without any robotics background."
            )
            st.button(
                "Start the beginner lesson", type="primary", key="continue_Beginner",
                on_click=go, args=("Beginner",),
            )
        with preview, st.container(key="overview_observation"):
            example = st.radio(
                "Recorded example",
                ["What does the robot see?", "What happened after the instruction?"],
                key="overview_example",
                horizontal=True,
            )
            if example == "What does the robot see?":
                overview_cameras()
            else:
                overview_rollout()
    st.subheader("Choose your learning level")
    routes = {
        "Beginner": ("Remember & Understand", "Identify the inputs and trace how SmolVLA uses them."),
        "Intermediate": ("Apply & Analyze", "Compare two instructions for the same robot scene."),
        "Advanced": ("Evaluate & Create", "Design a variation and evaluate your own prediction."),
    }
    with st.container(key="level_routes"):
        for column, (page, (level, lesson)) in zip(st.columns(3), routes.items(), strict=True):
            column.button(
                f"**{page} →**  \n{level}  \n{lesson}", key="route_" + page,
                width="stretch", on_click=go, args=(page,),
            )
    st.caption(
        "Simulation follows the policy into a LIBERO robot scene. "
        "Developer View connects each stage to its implementation and measurements."
    )
    model_catalog()


def overview_cameras():
    folder = ROOT / "assets/sample_inputs"
    sample = read_json(folder / "so100_observation.json")
    frame = sample["provenance"]
    st.markdown("**SO100 robot arm · Cube into the box**")
    st.write("**Instruction** · " + sample["instruction"])
    camera = st.radio("Camera view", ["Top", "Wrist"], horizontal=True, key="overview_camera")
    descriptions = {
        "Top": "The overhead view shows where the red cube and box are on the table.",
        "Wrist": "The wrist view shows the gripper and its immediate surroundings.",
    }
    st.image(
        str(folder / sample["images"][f"observation.images.{camera.lower()}"]),
        caption=descriptions[camera],
        width="stretch",
    )
    st.caption(
        f"Recorded observation · Episode {frame['episode_index']}, frame {frame['frame_index']}. "
        "SmolVLA received both views from this frame."
    )


def model_catalog():
    from vla_visualizer.ui.compare_models import open_comparison

    st.subheader("Which models can you study?")
    models = {
        "SmolVLA": (
            "Measured SO100 pipeline and LIBERO simulation",
            "Image, instruction and robot-state representations form a shared context. "
            "A flow-matching action expert uses that context to refine a sequence of continuous "
            "joint targets. You can inspect each stage of a saved SO100 run in this lab.",
            "Images, language and state → shared context → action expert → continuous actions",
            "Explore recorded SO100 predictions",
        ),
        "OpenVLA": (
            "Recorded inference · LIBERO Spatial",
            "The original 7B policy combines DINOv2 and SigLIP image features with a Llama 2 "
            "language backbone. It generates discrete action tokens one at a time and decodes "
            "them into robot controls.",
            "Image and language → vision features and language backbone → action tokens → controls",
            "Explore recorded action tokens",
        ),
        "π₀": (
            "Recorded inference · LIBERO Spatial",
            "A pretrained vision-language backbone supplies context to an action expert. "
            "The expert uses flow matching to produce a continuous action chunk. The paper "
            "studies multiple robot embodiments.",
            "Images, language and state → vision-language context → action expert → continuous actions",
            "Explore recorded action generation",
        ),
    }
    st.write(
        "SmolVLA, OpenVLA and π₀ connect perception to robot control. "
        "Choose a model to compare how two instructions changed its recorded predictions."
    )
    with st.container(border=True):
        choose, detail = st.columns([1, 2], gap="large")
        with choose:
            study = st.selectbox("Architecture to study", list(models), key="study_architecture")
            st.caption(models[study][0])
        with detail:
            st.markdown("**" + study + " architecture**")
            st.write(models[study][1])
            st.caption(models[study][2])
            st.markdown("[Read the " + study + " paper](" + REFERENCES[study] + ")")
            st.button(models[study][3], key="overview_open_model", on_click=open_comparison, args=(study,))


def beginner():
    example = _lesson_capture()
    st.title("Read a robot observation")
    st.caption("Beginner · Remember and Understand")
    st.write(
        "Look for the cube and the gripper. Which camera shows their relative positions? "
        "What tells the robot where the cube should go?"
    )
    st.subheader("What can the robot see?")
    with st.container(key="beginner_cameras"):
        top, wrist = st.columns(2)
        top.image(
            example["images"]["top"], caption="Top camera · locate the red cube relative to the arm.",
            width="stretch",
        )
        wrist.image(
            example["images"]["wrist"], caption="Wrist camera · inspect the area around the gripper.",
            width="stretch",
        )
    st.caption(example["frame"] + " · Both cameras recorded this observation.")
    st.markdown("[Jump to the measured SmolVLA pipeline](#inside-smolvla)")
    st.subheader("Find the object and destination")
    object_name = st.selectbox("Which object should move?", ["Choose an object", "Red cube", "Robot gripper"], key="lesson_object")
    destination = st.selectbox("Where should it go?", ["Choose a destination", "In the box", "On the gripper"], key="lesson_destination")
    if st.button("Check the object and destination", key="lesson_target_check"):
        if (object_name, destination) == ("Red cube", "In the box"):
            st.success("The camera shows the cube and box. The instruction tells the robot how they should relate.")
        else:
            st.info("Use the noun in the instruction to identify the object and the placement phrase to find its destination.")
    st.subheader("What is the goal?")
    st.html('<p class="vla-quote">“' + escape(example["instruction"]) + '”</p>')
    st.write(
        "The instruction supplies a relationship that the pixels alone cannot specify: "
        "the cube belongs in the box. The robot state supplies the arm and gripper positions "
        "when the cameras recorded the scene."
    )
    st.subheader("How does the policy choose an action?")
    st.html("""
        <div class="vla-path">
          <section><h3>Encode the inputs</h3>
            <p>A vision encoder turns each camera image into patch tokens. The tokenizer splits
            the instruction into tokens. A separate projection encodes the measured state.</p></section>
          <section><h3>Combine the information</h3>
            <p>SmolVLA processes these inputs into a shared context that the action expert
            can use throughout generation.</p></section>
          <section><h3>Predict the action chunk</h3>
            <p>The expert repeatedly refines an initial noise sample. The resulting chunk
            contains a sequence of target positions for the arm and gripper.</p></section>
        </div>
    """)
    with st.container(border=True):
        actions = example["actions"]
        st.markdown("**Inspect one target in the recorded prediction**")
        st.write(
            f"SmolVLA predicted {len(actions)} future actions from this one observation. "
            "Move through the chunk and compare each target with the recorded starting position."
        )
        step = st.slider(
            "Action within the predicted chunk", 1, len(actions), 1, key="beginner_action_step"
        )
        rows = []
        for joint, target in zip(example["state"], actions[step - 1], strict=True):
            rows.append({
                "Joint": joint["joint"].replace("_", " ").title(),
                "Measured start": round(joint["raw measured"], 2),
                "Predicted target": round(target, 2),
                "Unit": joint["raw unit"],
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("The starting state stays fixed as you move through the predicted targets.")
    st.write(
        "This recording ends at prediction. In Simulation, a step record and updated scene "
        "show that a command was applied. The environment’s success check answers a different "
        "question: did the robot achieve the goal?"
    )
    st.subheader("Check your understanding")
    goal = st.radio(
        "Which input specifies the goal?",
        ["Instruction", "Camera image", "Robot state"], index=None, key="beginner_goal",
    )
    outcome = st.radio(
        "Which evidence shows that an action was applied?",
        ["Predicted action chunk", "Simulator step record and updated scene", "Token L2 norm"],
        index=None, key="beginner_outcome",
    )
    if st.button("Check understanding", key="beginner_check"):
        if goal == "Instruction" and outcome == "Simulator step record and updated scene":
            st.success(
                "Correct. Language specifies the goal. A simulator step and its resulting "
                "observation provide evidence that the command was applied."
            )
        else:
            if goal != "Instruction":
                st.info("Revisit the words beside the camera views. Which input names the goal?")
            if outcome != "Simulator step record and updated scene":
                st.info("Look for evidence from the environment after it receives a command.")

    with st.expander("Distinguish the five parts of a VLA interaction"):
        st.table(pd.DataFrame([
            ("Camera observation", "What the scene looks like before the command."),
            ("Language instruction", "Which object to move and where it should go."),
            ("Robot state", "Joint and gripper positions measured at the starting observation."),
            ("Predicted action", "Targets estimated by the policy."),
            ("Next observation", "What the camera sees after the environment applies a command."),
        ], columns=["Evidence", "Meaning"]))
        part = st.radio(
            "In the SO100 example, what does the measured starting arm position represent?",
            ["Robot state", "Predicted action", "Next observation"], index=None, key="beginner_state_check",
        )
        if part == "Robot state":
            st.success("It describes the robot at the instant of the recorded observation.")
        elif part:
            st.info("The starting position came from the recording. The policy predicted the later targets.")
    from vla_visualizer.ui.compare_models import open_comparison, select_model

    st.subheader("Follow the same principle through a model")
    model = select_model("beginner_model_comparison")
    st.button("Explore " + model + " in Compare VLA models", key="beginner_open_comparison",
              on_click=open_comparison, args=(model,))


def _trial_manager():
    from vla_visualizer.ui.workflow import manager

    return manager()


def submit_trial(key, instruction):
    validate_instruction(instruction, "baseline")
    cfg = JobConfig(
        kind="experiment",
        instruction=CANONICAL_INSTRUCTION,
        comparison_instruction=instruction,
        seed=0,
        device="cpu",
    )
    fingerprint = sha256(json.dumps(asdict(cfg), sort_keys=True).encode()).hexdigest()
    prior = st.session_state.get("trial_" + key)
    if (
        prior
        and prior["fingerprint"] == fingerprint
        and _trial_manager().status(prior["job_id"], st.session_state["job_owner"])["state"]
        in ({"completed"} | ({"starting", "running"}))
    ):
        st.info(
            "Reusing this session’s matched experiment. Visualization and repeated clicks do not submit another run."
        )
        return
    owner = st.session_state.setdefault("job_owner", uuid.uuid4().hex)
    job = _trial_manager().submit(cfg, owner)
    st.session_state["prediction_for_" + job] = st.session_state.get(
        "notebook_" + key + "_hypothesis", ""
    )
    if prior and _trial_manager().status(prior["job_id"], owner)["state"] == "completed":
        st.session_state["displayed_trial_" + key] = prior
    st.session_state["trial_" + key] = {
        "job_id": job,
        "fingerprint": fingerprint,
        "config": asdict(cfg),
    }


def open_recorded_pair():
    manifest = ROOT / "assets/education/guided/manifest.json"
    if not manifest.exists():
        raise ValueError(
            "No verified matched recording is prepared yet. Run the experiment explicitly."
        )
    refs = read_json(manifest)
    pair = {}
    for label in ["baseline", "variation"]:
        path = (manifest.parent / refs[label]).resolve()
        if not path.is_relative_to(manifest.parent.resolve()):
            raise ValueError("Recorded experiment path escapes its directory.")
        pair[label] = load_run(path.read_bytes()).read()
    return pair


def trial_feedback(key, *, display_result=True):
    trial = st.session_state.get("trial_" + key)
    if not trial:
        return
    state = _trial_manager().status(trial["job_id"], st.session_state["job_owner"])["state"]
    st.fragment(run_every=1.0 if state not in TERMINAL else None)(_trial_body)(
        key, state, display_result
    )


def _trial_body(key, initial_state, display_result):
    if st.session_state.get("learning_page") == "Beginner":
        st.rerun()
    trial = st.session_state.get("trial_" + key)
    if not trial:
        return
    manager = _trial_manager()
    owner = st.session_state["job_owner"]
    job = trial["job_id"]
    status = manager.status(job, owner)
    if initial_state not in TERMINAL and status["state"] in TERMINAL:
        st.rerun()
    st.caption(
        "Matched experiment · "
        + job
        + " · "
        + status["state"]
        + " · "
        + present(status["progress"].get("phase", "Waiting"))
    )
    if status["state"] not in TERMINAL:
        st.info(
            "Real execution: two sequential inference requests in one bounded worker. Model loading can take time. Results appear after completion."
        )
        if st.button("Cancel matched experiment", key="trial_cancel_" + key):
            manager.cancel(job, owner)
    elif status["state"] == "completed":
        st.session_state["displayed_trial_" + key] = trial
    else:
        st.warning(
            "The experiment " + status["state"] + ". Any previous result is still available."
        )
        error = manager.directory(job) / "error.json"
        if error.exists():
            st.json(present(read_json(error)))
    displayed = st.session_state.get("displayed_trial_" + key)
    if displayed and display_result:
        directory = manager.directory(displayed["job_id"])
        pair = {
            label: load_run((directory / label / "replay.json").read_bytes()).read()
            for label in ("baseline", "variation")
        }
        show_comparison(pair, key, displayed)


def action_probe(pair, key):
    base = pair["baseline"]
    names = base["view_spec"]["joint_names"]
    stages = len(base["capture"]["actions"])
    left, right = st.columns([1, 2])
    joint = left.selectbox("Action dimension", names, key="comparison_joint_" + key)
    step = right.slider("Predicted action step", 1, stages, key="comparison_step_" + key)
    dimension = names.index(joint)
    gripper = dimension == 5
    unit = "%" if gripper else "°"
    difference_unit = " pp" if gripper else "°"
    curves = pd.DataFrame(
        {
            label.title(): [row[dimension] for row in run["capture"]["actions"]]
            for label, run in pair.items()
        },
        index=pd.RangeIndex(1, stages + 1, name="Step"),
    )
    baseline, variation = (float(curves.at[step, label]) for label in ("Baseline", "Variation"))
    delta = variation - baseline
    series = curves.reset_index().melt(id_vars="Step", var_name="Instruction", value_name="Target")
    x = {
        "field": "Step",
        "type": "quantitative",
        "title": "Predicted action step",
        "scale": {"domain": [1, stages], "nice": False},
    }
    y = {
        "field": "Target",
        "type": "quantitative",
        "title": "Gripper target (%)" if gripper else "Joint target (degrees)",
        "scale": {"zero": False},
    }
    color = {
        "field": "Instruction",
        "type": "nominal",
        "scale": {"domain": ["Baseline", "Variation"], "range": ["#007872", "#9c4926"]},
    }
    st.vega_lite_chart(
        series,
        {
            "height": 220,
            "layer": [
                {
                    "mark": "line",
                    "encoding": {
                        "x": x,
                        "y": y,
                        "color": color,
                        "strokeDash": {"field": "Instruction", "type": "nominal", "legend": None},
                    },
                },
                {
                    "data": {"values": [{"Step": step}]},
                    "mark": {"type": "rule", "color": "#61758a", "strokeDash": [3, 4]},
                    "encoding": {"x": x},
                },
                {
                    "transform": [{"filter": {"field": "Step", "equal": step}}],
                    "mark": {"type": "point", "filled": True, "size": 85},
                    "encoding": {
                        "x": x,
                        "y": y,
                        "color": color,
                        "tooltip": [
                            {"field": "Instruction", "type": "nominal"},
                            {"field": "Step", "type": "quantitative"},
                            {"field": "Target", "type": "quantitative", "format": ".3f"},
                        ],
                    },
                },
            ],
        },
        use_container_width=True,
    )
    for panel, label, value in zip(
        st.columns(3),
        ["Baseline", "Variation", "Variation − baseline"],
        [f"{baseline:.3f}{unit}", f"{variation:.3f}{unit}", f"{delta:+.3f}{difference_unit}"],
        strict=True,
    ):
        panel.metric(label, value)
    st.caption(
        f"The vertical line marks step {step} of {stages}. Each point is a predicted "
        + (
            "gripper position. The difference is in percentage points."
            if gripper
            else "joint position in calibrated degrees."
        )
    )
    return {
        "step": step,
        "dimension": joint,
        "baseline": baseline,
        "variation": variation,
        "variation_minus_baseline": delta,
        "unit": "percent" if gripper else "degrees",
        "difference_unit": "percentage points" if gripper else "degrees",
    }


def comparison_notebook(pair, key, trial, job, summary, point):
    # A different completed experiment has its own conclusion and submitted hypothesis.
    fields = ("claim", "evidence", "limitation")
    notes = {"hypothesis": st.session_state.get("prediction_for_" + job, "")}
    if not trial:
        notes["hypothesis"] = st.session_state.get("notebook_intermediate_hypothesis", "")
    if key == "advanced":
        saved = st.session_state.setdefault("conclusions_by_run", {})
        if st.session_state.get("conclusion_run") != job:
            for field in fields:
                st.session_state["notebook_advanced_" + field] = saved.get(job, {}).get(field, "")
            st.session_state["conclusion_run"] = job
        st.subheader("Evaluate your prediction")
        if notes["hypothesis"]:
            st.write("Your submitted prediction", notes["hypothesis"])
        else:
            st.caption("No prediction was saved in this session for this run.")
        notebook("What claim can you make about this observation?", key + "_claim")
        notebook("Which token, joint and action step support that claim?", key + "_evidence")
        notebook("What would you need to observe to evaluate task success?", key + "_limitation")
        saved[job] = {field: st.session_state["notebook_advanced_" + field] for field in fields}
        notes.update(saved[job])
    export = {
        "schema_version": 1,
        "configuration": trial["config"]
        if trial
        else {"source": "verified recorded matched experiment"},
        "job_id": job,
        "result_references": {label: r["manifest"]["run_id"] for label, r in pair.items()},
        "comparison": summary,
        "selected_measurement": point,
        "interpretation": notes,
    }
    st.session_state["notebook_export_" + key] = export
    st.download_button(
        "Download experiment notebook",
        json.dumps(export, indent=2),
        file_name="vla_experiment_" + key + ".json",
        mime="application/json",
        key="notebook_download_" + key,
    )


def comparison_inputs(pair, key):
    for label, run in pair.items():
        tokens = language_rows(run["capture"])
        st.html(
            '<p style="margin:0 0 .35rem"><strong>'
            + label.title()
            + " instruction</strong><br>"
            + escape(run["manifest"]["instruction"])
            + f"<br><small>{len(tokens)} unmasked tokens</small></p>"
        )
    with st.expander("Compare tokens and embedding norms"):
        for label, run in pair.items():
            tokens = language_rows(run["capture"])
            st.markdown("**" + label.title() + " tokens**")
            st.markdown(
                " ".join(
                    '<code title="Token ID '
                    + str(t["token_id"])
                    + '">'
                    + escape(t["token"])
                    + "</code>"
                    for t in tokens
                ),
                unsafe_allow_html=True,
            )
            native = next(
                r
                for r in run["capture"]["intermediates"]["stages"]
                if r["stage_name"] == "language_tokenization"
            )
            st.code(json.dumps(native["context"]["task"], ensure_ascii=False), language="json")
            st.dataframe(
                pd.DataFrame(language_rows(run["capture"], reveal_padding=True)).rename(
                    columns={"embedding L2": "Token L2 norm"}
                ),
                hide_index=True,
            )
    if key != "advanced":
        with st.expander("Record your prediction"):
            notebook(
                "Which part of the predicted movement might change?", "intermediate_hypothesis"
            )


def show_comparison(pair, key, trial=None):
    summary = compare_runs(pair["baseline"], pair["variation"])
    if trial:
        job = trial["job_id"]
        st.subheader("Your measured comparison")
        st.caption("Displayed experiment run " + job)
    else:
        job = read_json(ROOT / "assets/education/guided/manifest.json")["job_id"]
        st.subheader("Explore a recorded comparison")
        st.caption("Two saved CPU inference runs · SO100 · episode 0, frame 0")
    inputs, evidence = st.columns([1, 2], gap="medium")
    with inputs:
        comparison_inputs(pair, key)
    with evidence:
        point = action_probe(pair, key)
    with st.expander("Check the shared inputs and all six action dimensions"):
        import base64

        base = pair["baseline"]
        st.write(
            "Matched camera pixels, robot state, checkpoint, processors, seed and initial noise."
        )
        for panel, (camera, image) in zip(st.columns(2), base["images"].items(), strict=True):
            panel.image(
                base64.b64decode(image["png_base64"]),
                caption=camera.split(".")[-1] + " · shared recorded input",
                width="stretch",
            )
        st.dataframe(state_rows(base["capture"], base["view_spec"]), hide_index=True)
        st.dataframe(summary["differences_by_dimension"], hide_index=True)
        st.caption(
            f"Experiment {job} · {summary['sample_identity']} · seed {summary['seed']} · "
            f"checkpoint {summary['checkpoint']} @ {summary['revision']}"
        )
        for label, run in pair.items():
            st.caption(label.title() + " capture " + run["manifest"]["run_id"])
    st.caption(
        "These targets are predictions for one saved observation. The worker applied zero simulator "
        "steps. Evaluating task success requires a rollout and its outcome."
    )

    def inspect_variation():
        st.session_state["education_run"] = load_run(json.dumps(pair["variation"]))
        go("Beginner", focus_pipeline=True)

    st.button(
        "Inspect this variation in the explorer",
        key="inspect_variation_" + key,
        on_click=inspect_variation,
    )
    comparison_notebook(pair, key, trial, job, summary, point)


def activity(advanced=False):
    key = "advanced" if advanced else "intermediate"
    st.header("Advanced · Evaluate and Create" if advanced else "Intermediate · Apply and Analyze")
    st.write(
        "Design a wording change, run the same policy twice and use the measured differences "
        "to evaluate your hypothesis."
        if advanced
        else "How much does rewording a command change what the same robot would do?"
    )
    if advanced:
        st.markdown("**Baseline instruction**")
        st.write(CANONICAL_INSTRUCTION)
        with st.expander("Inspect the fixed observation and controls"):
            observation = read_observation(sample_path())
            for panel, (camera, image) in zip(
                st.columns(2), observation.images.items(), strict=True
            ):
                panel.image(image, caption=camera.split(".")[-1], width="stretch")
            st.write("Measured state", list(observation.state))
            st.caption(
                "Both predictions use the same SO100 checkpoint, recorded episode 0 / frame 0, "
                "camera pixels, preprocessing, robot state, CPU seed 0 and initial noise."
            )
        instruction = notebook(
            "Write your variation",
            "advanced_instruction",
            "Carefully pick up the cube and place it inside the box.",
            False,
        )
        notebook(
            "What will change, and what evidence would support your prediction?",
            "advanced_hypothesis",
        )
        st.caption(
            "Use one line of 1–256 characters. The policy was trained for SO100 pick-and-place."
        )
    else:
        instruction = GUIDED_INSTRUCTION
        evidence = st.container()
    if advanced:
        run_button = st.button("Run authored experiment", key="run_advanced")
    else:
        with st.expander("Repeat the recorded experiment with a new worker"):
            run_button = st.button("Run guided comparison", key="run_intermediate")
            if st.button("Open verified recorded comparison", key="open_guided_recording"):
                st.session_state["intermediate_evidence_source"] = "Course recording"
    if run_button:
        try:
            submit_trial(key, instruction)
            if not advanced:
                st.session_state["intermediate_evidence_source"] = "My experiment"
        except (ValueError, RuntimeError, PermissionError) as exc:
            st.error(present(str(exc)))

    owner = st.session_state.setdefault("job_owner", uuid.uuid4().hex)
    manager = _trial_manager()
    choices = []
    for row in manager.completed(owner, "experiment"):
        cfg = read_json(manager.directory(row["run_id"]) / "config.json")
        if advanced or cfg.get("comparison_instruction") == GUIDED_INSTRUCTION:
            choices.append(row["run_id"])
    if choices:
        with st.expander("Reopen a completed experiment"):
            select_key = "reopen_trial_" + key
            if st.session_state.get(select_key) not in choices:
                st.session_state[select_key] = choices[0]
            selected = st.selectbox(
                "Completed matched experiments",
                choices,
                format_func=lambda value: "Experiment " + value[:12],
                key=select_key,
            )
            if st.button("Open completed experiment", key="reopen_trial_button_" + key):
                cfg = read_json(manager.directory(selected) / "config.json")
                cfg = {name: cfg[name] for name in JobConfig.__dataclass_fields__ if name in cfg}
                st.session_state["trial_" + key] = {
                    "job_id": selected,
                    "config": cfg,
                    "fingerprint": sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
                }
                if not advanced:
                    st.session_state["intermediate_evidence_source"] = "My experiment"

    trial = st.session_state.get("trial_" + key)
    if trial and trial["config"]["comparison_instruction"] != instruction:
        st.caption(
            "This draft differs from the submitted instruction. Run it to collect a new result."
        )
    if advanced:
        trial_feedback(key)
        return
    with evidence:
        source = "Course recording"
        if trial:
            source = st.radio(
                "Evidence to inspect",
                ["Course recording", "My experiment"],
                horizontal=True,
                key="intermediate_evidence_source",
            )
        trial_feedback(key, display_result=source == "My experiment")
        if source == "Course recording":
            try:
                show_comparison(open_recorded_pair(), "recorded_guided")
            except (ValueError, OSError) as exc:
                st.warning("The recorded comparison could not be opened. " + present(str(exc)))
    answer = st.radio(
        "What can this comparison establish?",
        [
            "How predictions change under matched inputs",
            "That the cube reached the box",
            "That this wording improves all tasks",
        ],
        index=None,
        key="interpretation_answer",
    )
    if st.button("Check interpretation", key="interpretation_check"):
        if answer == "How predictions change under matched inputs":
            st.success(
                "Correct. The difference describes these two predictions. Testing whether a "
                "command moves the cube into the box requires environment steps and a success signal."
            )
        else:
            st.info(
                "Look at what was measured. The curves contain target positions for a single "
                "observation. What additional evidence would show that the cube reached the box?"
            )
    next_page("Advanced")


SOURCES = {
    "top_vision": ("adapters/smolvla.py", "preprocess", "vision_top"),
    "top_connector": ("adapters/smolvla_inspection.py", "__init__", "connector_top"),
    "wrist_vision": ("adapters/smolvla.py", "preprocess", "vision_wrist"),
    "wrist_connector": ("adapters/smolvla_inspection.py", "__init__", "connector_wrist"),
    "language_tokens": ("adapters/smolvla.py", "preprocess", "tokens"),
    "language_embedding": ("adapters/smolvla_inspection.py", "capture_inputs", "language"),
    "state_normalize": ("adapters/smolvla.py", "preprocess", "normalize"),
    "state_project": ("adapters/smolvla_inspection.py", "__init__", "projection"),
    "prefix": ("adapters/smolvla_inspection.py", "__init__", "prefix"),
    "vlm_context": ("adapters/smolvla_inspection.py", "_prefix_output", "vlm_context"),
    "initial_noise": ("adapters/smolvla.py", "run_inference", "initial_noise"),
    "action_state": ("adapters/smolvla_trace.py", "_profile", "action_state"),
    "time_embedding": ("adapters/smolvla_trace.py", "_profile", "time_embedding"),
    "conditioning": ("adapters/smolvla_inspection.py", "__init__", "conditioning"),
    "expert": ("adapters/smolvla_inspection.py", "_callback", "expert"),
    "velocity": ("adapters/smolvla_inspection.py", "__init__", "velocity"),
    "solver_update": ("adapters/smolvla_trace.py", "_profile", "solver_update"),
    "loop_next": ("adapters/smolvla_trace.py", "_profile", "next"),
    "actions": ("adapters/smolvla.py", "run_inference", "actions"),
}


def source_excerpt(relative, function):
    return _function_lines((ROOT / "vla_visualizer" / relative).read_text(), function)


def _function_lines(content, function, class_name=None):
    tree = ast.parse(content)
    if class_name:
        tree = next(
            (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name),
            None,
        )
        if tree is None:
            raise ValueError(f"Class not found: {class_name}")
    node = next(
        (
            n
            for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == function
        ),
        None,
    )
    if node is None:
        raise ValueError("Source boundary unavailable: " + function)
    lines = content.splitlines()
    return "\n".join(
        f"{i + 1}: {lines[i]}"
        for i in range(node.lineno - 1, min(node.end_lineno, node.lineno + 75))
    )


def developer():
    from vla_visualizer.ui.education_views import STAGES, pipeline_visuals

    st.title("From a diagram stage to its code")
    st.write(
        "Choose a stage to see where this application measures it. Open a recording in Beginner "
        "to match the code to a specific tensor or action."
    )
    current = st.session_state.get("edu_stage")
    if st.session_state.get("developer_stage") not in STAGES and current in STAGES:
        st.session_state["developer_stage"] = current

    def select_source_stage():
        if st.session_state.get("education_run"):
            st.session_state.update(
                edu_stage=st.session_state["developer_stage"],
                edu_playing=False,
                edu_pause_reason="Developer stage selected",
            )

    stage = st.selectbox(
        "Implementation stage",
        list(STAGES),
        format_func=STAGES.get,
        key="developer_stage",
        on_change=select_source_stage,
    )
    relative, function, key = SOURCES[stage]
    run = st.session_state.get("education_run")
    if run:
        data = run.read()
        st.caption(
            "Evidence source: the last opened dataset-inference capture. Source selection also updates the Beginner explorer. Training events are available in Advanced."
        )
        from vla_visualizer.ui.pipeline_evidence import enrich

        measured = enrich(
            data,
            pipeline_visuals(
                data, data["manifest"]["instruction"], st.session_state.get("edu_flow", 0)
            ),
            st.session_state.get("edu_flow", 0),
        ).get(key, {})
        st.json(
            present(
                {
                    "capture": data["manifest"]["run_id"],
                    "pipeline_stage": stage,
                    "mapping": measured.get("mapping", "Not recorded"),
                    "shape": measured.get("shape", "Not recorded"),
                }
            )
        )
    else:
        st.info(
            "Open a captured run in the explorer to connect a source boundary to its actual record and shape."
        )
    st.button(
        "Return to the Beginner explorer", key="developer_to_explorer", on_click=go,
        args=("Beginner",), kwargs={"focus_pipeline": True},
    )
    st.subheader("Application source")
    st.caption("vla_visualizer/" + relative + " · " + function)
    st.code(source_excerpt(relative, function), language="python")
    if st.toggle("Read the installed SmolVLA policy source", key="developer_show_policy"):
        from importlib.metadata import PackageNotFoundError, distribution

        method = "embed_prefix"
        if stage in {"action_state", "time_embedding", "conditioning", "expert", "velocity"}:
            method = "denoise_step"
        elif stage in {"initial_noise", "solver_update", "loop_next", "actions"}:
            method = "sample_actions"
        try:
            package = distribution("lerobot")
            path = package.locate_file("lerobot/policies/smolvla/modeling_smolvla.py")
            excerpt = _function_lines(path.read_text(), method, class_name="VLAFlowMatching")
        except (PackageNotFoundError, OSError, ValueError, SyntaxError):
            st.info("The SmolVLA policy source is unavailable in this installation.")
        else:
            st.caption(f"LeRobot {package.version} · VLAFlowMatching.{method}")
            st.code(excerpt, language="python")
    with st.expander("Capture replay and actual simulator handoff source"):
        for relative, function in [
            ("inference/replay.py", "make_run"),
            ("simulation/policy.py", "action"),
            ("simulation/rollout.py", "run_rollout"),
        ]:
            st.write("vla_visualizer/" + relative + " · " + function)
            st.code(source_excerpt(relative, function), language="python")
    st.caption(
        "Simulator source is implemented, but source alone is not rollout evidence. The Simulation mode reports actual prerequisites and available records."
    )
    with st.expander("Source build identity"):
        build_files = sorted(
            p for p in (ROOT / "vla_visualizer").rglob("*")
            if p.is_file() and p.suffix in {".py", ".html", ".css", ".js", ".json"}
        )
        digest = sha256(
            b"".join(p.relative_to(ROOT).as_posix().encode() + p.read_bytes() for p in build_files)
        ).hexdigest()
        st.code("Source build SHA256: " + digest, language=None)
