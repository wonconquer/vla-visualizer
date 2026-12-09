"""Learner activities built on existing capture, replay and bounded worker contracts."""

from dataclasses import asdict
from hashlib import sha256
from html import escape
import ast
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
from vla_visualizer.ui.presentation import present

PAGES = ["Start Here", "Explore a Model", "Simulation", "Experiments"]
EXPERIMENTS = ["Guided comparison", "Authored experiment", "Training and checkpoints"]
GUIDED_INSTRUCTION = "Place the cube into the box."
REFERENCES = {
    "SmolVLA": "https://arxiv.org/abs/2506.01844",
    "OpenVLA": "https://proceedings.mlr.press/v270/kim25c.html",
    "π₀": "https://arxiv.org/abs/2410.24164",
    "Learning taxonomy": "https://doi.org/10.1207/s15430421tip4104_2",
}


def go(page, experiment=None):
    st.session_state["learning_page"] = page
    st.session_state["developer_open"] = False
    st.session_state["edu_playing"] = False
    if experiment is not None:
        st.session_state["experiment_track"] = experiment


def navigation():
    state = st.session_state
    if state.get("learning_page") not in PAGES:
        go("Start Here")
    state["_learning_page"] = state["learning_page"]

    def selected():
        go(state["_learning_page"])

    st.sidebar.title("VLA Model Explorer")
    st.sidebar.radio("Explore the lab", PAGES, key="_learning_page", on_change=selected)
    if state.get("developer_open"):
        st.sidebar.button(
            "Back to " + state["learning_page"], on_click=go, args=(state["learning_page"],)
        )
        return "Developer View"

    def open_developer():
        state.update(developer_open=True, edu_playing=False)

    st.sidebar.button("Developer View", key="open_developer", on_click=open_developer)
    return state["learning_page"]


def experiment_navigation():
    st.session_state["_experiment_track"] = st.session_state.setdefault(
        "experiment_track", EXPERIMENTS[0]
    )

    def selected():
        st.session_state["experiment_track"] = st.session_state["_experiment_track"]
        st.session_state["edu_playing"] = False

    return st.radio(
        "Choose an activity",
        EXPERIMENTS,
        horizontal=True,
        key="_experiment_track",
        on_change=selected,
    )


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


def next_page(page, experiment=None):
    label = experiment or page
    st.button("Continue to " + label, key="continue_" + label, on_click=go, args=(page, experiment))


def introduction():
    st.title("Learn how a robot turns observations into actions")
    st.write(
        "A vision-language-action (VLA) model uses visual observations and a language instruction to predict how a robot should act. Some models also use the robot’s current state. In this lab, you will follow a pick-and-place instruction from camera images and text to a sequence of robot actions. The lab is designed for students and newcomers to robot learning."
    )
    st.write(
        "Why it matters: a language-conditioned policy can connect a requested goal with visual context and robot control. Here you can inspect that connection without access to a physical robot. Start with the vocabulary, compare two wordings, then design an experiment of your own."
    )
    st.info(
        "You need no robotics background. A recorded observation is a saved camera/state sample; a prediction alone does not establish that a robot completed the task."
    )
    simple_diagram()
    st.markdown(
        "**Your route:** Beginner introduces inputs and checks understanding. Intermediate controls an instruction experiment. Advanced lets you author and evaluate a variation. Developer View maps the explorer to real source and captures."
    )
    model_catalog()


def simple_diagram():
    st.markdown(
        """<svg role="img" aria-label="Conceptual VLA information flow: cameras, instruction and robot state enter a policy, which predicts an action chunk" viewBox="0 0 900 150" style="width:100%;max-height:180px;background:#f5f8fc;border-radius:12px">
    <defs><marker id="simple-arrow" markerWidth="7" markerHeight="7" refX="6" refY="3" orient="auto"><path d="M0 0L6 3L0 6" fill="#5262a4"/></marker></defs>
    <g fill="white" stroke="#8b9bbb"><rect x="12" y="10" width="245" height="34" rx="7"/><rect x="12" y="58" width="245" height="34" rx="7"/><rect x="12" y="106" width="245" height="34" rx="7"/><rect x="365" y="40" width="185" height="70" rx="9"/><rect x="675" y="40" width="210" height="70" rx="9"/></g>
    <g font-size="17" fill="#1d344f" font-family="Arial,sans-serif"><text x="25" y="33">Top + wrist observations</text><text x="25" y="81">Instruction: goal in words</text><text x="25" y="129">Measured robot state</text><text x="385" y="80">VLA policy</text><text x="694" y="80">Predicted action chunk</text></g>
    <g fill="none" stroke="#5262a4" stroke-width="2" marker-end="url(#simple-arrow)"><path d="M257 27H300V60H365"/><path d="M257 75H365"/><path d="M257 123H320V95H365"/><path d="M550 75H675"/></g></svg>""",
        unsafe_allow_html=True,
    )
    st.caption(
        "Conceptual information dependencies. The branches do not claim simultaneous sensor acquisition or concurrent model calls. Open Explore a Model for the measured SmolVLA pipeline."
    )


def model_catalog():
    st.subheader("Model architecture catalog")
    descriptions = {
        "SmolVLA": (
            "Runnable: verified SO100 dataset inference",
            "A compact vision-language backbone encodes images, instruction and state. A flow-matching action expert predicts continuous action chunks through iterative updates. This lab traces the installed checkpoint; its inference is synchronous even though the paper also describes asynchronous deployment.",
        ),
        "OpenVLA": (
            "Architecture overview",
            "A 7B model combines DINOv2 and SigLIP visual features with a Llama 2 backbone. The original policy represents actions as discretized tokens generated autoregressively. Its embodiment-specific outputs cannot be compared numerically with SO100 joints just by matching array dimensions.",
        ),
        "π₀": (
            "Architecture overview",
            "A pretrained vision-language model conditions a separate action expert that generates continuous actions with flow matching. The paper studies diverse robot embodiments. This architecture is available for study here; its own compatible checkpoint and verified adapter are not installed.",
        ),
    }
    for col, (name, (status, description)) in zip(st.columns(3), descriptions.items(), strict=True):
        with col:
            st.markdown("### " + name)
            st.caption(status)
            st.write(description)
            st.markdown("[Primary paper](" + REFERENCES[name] + ")")
    st.caption(
        "Only SmolVLA is registered as runnable. LIBERO is a separate SmolVLA scenario with unverified prerequisites. OpenVLA and π₀ are not executable options. Architecture descriptions are study summaries, not measured activations."
    )
    study = st.selectbox("Architecture to study", list(descriptions), key="study_architecture")
    pathways = {
        "SmolVLA": [
            "Images + language + state",
            "Compact VLM context",
            "Flow-matching action expert",
            "Continuous action chunk",
        ],
        "OpenVLA": [
            "Image + language",
            "DINOv2 / SigLIP features and Llama 2",
            "Autoregressive action tokens",
            "Embodiment-specific decoded action",
        ],
        "π₀": [
            "Images + language + state",
            "Pretrained VLM context",
            "Continuous flow-matching action expert",
            "Embodiment-specific action chunk",
        ],
    }
    st.markdown("**Architecture overview · " + study + "**")
    st.write(" → ".join(pathways[study]))
    st.caption(
        "Conceptual summary of representation and output choices. Selecting an architecture here does not load a model or change the executable SmolVLA checkpoint."
    )


def beginner():
    st.header("Beginner · Remember and Understand")
    st.write(
        "Goal: identify what the model sees, what specifies the task, and what its output means. Inspect both recorded cameras, read the instruction and state, then answer the knowledge check."
    )
    obs = read_observation(sample_path())
    for col, (camera, image) in zip(st.columns(2), obs.images.items(), strict=True):
        col.image(
            image,
            caption=camera.split(".")[-1] + " · recorded episode 0 / frame 0",
            width="stretch",
        )
    st.write("Instruction: " + obs.instruction)
    st.table(
        pd.DataFrame(
            [
                {
                    "Term": "Observation",
                    "Meaning": "What the cameras recorded",
                    "Example": "Top and wrist RGB views",
                },
                {
                    "Term": "Instruction",
                    "Meaning": "The requested goal",
                    "Example": obs.instruction,
                },
                {
                    "Term": "Robot state",
                    "Meaning": "Measured joint positions, not a goal",
                    "Example": "Six SO100 values before normalization",
                },
                {
                    "Term": "Action",
                    "Meaning": "One predicted control target",
                    "Example": "Five joint targets and one gripper target",
                },
                {
                    "Term": "Action chunk",
                    "Meaning": "A sequence of future predicted targets",
                    "Example": "50 actions; no simulator step occurred in this dataset run",
                },
            ]
        )
    )
    simple_diagram()
    st.subheader("Check your understanding")
    goal = st.radio(
        "Which input specifies the goal?",
        ["Instruction", "Camera image", "Robot state"],
        index=None,
        key="beginner_goal",
    )
    outcome = st.radio(
        "Which evidence shows that an action was applied?",
        ["Predicted action chunk", "Simulator step record and updated scene", "Token L2 norm"],
        index=None,
        key="beginner_outcome",
    )
    if st.button("Check understanding", key="beginner_check"):
        if goal == "Instruction" and outcome == "Simulator step record and updated scene":
            st.success(
                "Correct. Language specifies the goal. Applied-action records and updated simulator observations demonstrate execution; predicted targets alone do not."
            )
        else:
            st.info(
                "The instruction specifies the goal. A predicted chunk describes what the policy would command. Only an actual simulator step record and updated scene show execution. Try again using those distinctions."
            )
    st.write(
        "Next, open a real recorded loop and follow the independent camera, language and state branches in Explore a Model."
    )
    next_page("Explore a Model")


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


def trial_feedback(key):
    trial = st.session_state.get("trial_" + key)
    if not trial:
        return
    state = _trial_manager().status(trial["job_id"], st.session_state["job_owner"])["state"]
    st.fragment(run_every=1.0 if state not in TERMINAL else None)(_trial_body)(key, state)


def _trial_body(key, initial_state):
    if st.session_state.get("learning_page") == "Explore a Model":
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
    if displayed:
        directory = manager.directory(displayed["job_id"])
        pair = {
            label: load_run((directory / label / "replay.json").read_bytes()).read()
            for label in ("baseline", "variation")
        }
        show_comparison(pair, key, displayed)


def show_comparison(pair, key, trial=None):
    summary = compare_runs(pair["baseline"], pair["variation"])
    st.subheader("Measured comparison")
    if trial:
        st.caption("Displayed experiment run " + trial["job_id"])
    else:
        manifest = read_json(ROOT / "assets/education/guided/manifest.json")
        st.caption("Original recorded experiment run " + manifest["job_id"])
    st.success("Matched observation, checkpoint, processors, seed and measured initial noise.")
    st.caption(
        "Saved-result playback · " + summary["sample_identity"] + " · seed " + str(summary["seed"])
    )
    for col, label in zip(st.columns(2), ["baseline", "variation"], strict=True):
        run = pair[label]
        with col:
            st.markdown("**" + label.title() + " instruction**")
            st.write(run["manifest"]["instruction"])
            st.caption("Capture " + run["manifest"]["run_id"][:12])
            native = next(
                r
                for r in run["capture"]["intermediates"]["stages"]
                if r["stage_name"] == "language_tokenization"
            )
            st.code(json.dumps(native["context"]["task"], ensure_ascii=False), language="json")
            tokens = language_rows(run["capture"], reveal_padding=True)
            st.markdown(
                " ".join(
                    '<span title="ID '
                    + str(t["token_id"])
                    + "; "
                    + ("valid" if t["valid"] else "padding")
                    + '" style="display:inline-block;padding:4px;margin:2px;border:1px solid #8294ac;background:'
                    + ("#edf2ff" if t["valid"] else "#e8e8e8")
                    + ';color:#172c46;border-radius:4px">'
                    + escape(t["token"])
                    + "</span>"
                    for t in tokens
                ),
                unsafe_allow_html=True,
            )
            st.caption(
                "Actual token strings, IDs and masks. Gray tokens are masked padding; this is not attention."
            )
            with st.expander("Token and embedding measurements · " + label):
                st.dataframe(
                    pd.DataFrame(tokens).rename(columns={"embedding L2": "Token L2 norm"}),
                    hide_index=True,
                )
    st.markdown("**Shared input cameras and measured state**")
    base = pair["baseline"]
    import base64

    for col, (camera, image) in zip(st.columns(2), base["images"].items(), strict=True):
        col.image(
            base64.b64decode(image["png_base64"]),
            caption=camera.split(".")[-1] + " · same recorded pixels in both runs",
            width="stretch",
        )
    with st.expander("Raw and normalized robot state"):
        st.dataframe(state_rows(base["capture"], base["view_spec"]), hide_index=True)
    st.dataframe(summary["differences_by_dimension"], hide_index=True)
    names = base["view_spec"]["joint_names"]
    joint = st.selectbox("Joint action dimension", names[:5], key="comparison_joint_" + key)
    index = names.index(joint)
    left, right = st.columns(2)
    for col, dimension, unit in [
        (left, index, "Calibrated degrees"),
        (right, 5, "Calibrated gripper percent"),
    ]:
        with col:
            st.write(names[dimension])
            df = pd.DataFrame(
                {
                    label: [row[dimension] for row in pair[label]["capture"]["actions"]]
                    for label in ["baseline", "variation"]
                }
            )
            st.line_chart(df, x_label="Action index within final chunk", y_label=unit)
    st.caption(
        "Both curves share the axes within each panel. Joint degrees and gripper percentages have separate axes. Difference in gripper position is measured in percentage points."
    )
    st.info(
        "Outcome: not evaluated. Simulator control steps: 0. These predictions did not move the recorded scene. Small or zero differences are valid observations and do not prove success or improvement."
    )

    def inspect_variation():
        st.session_state["education_run"] = load_run(json.dumps(pair["variation"]))
        go("Explore a Model")

    st.button(
        "Inspect this variation in the explorer",
        key="inspect_variation_" + key,
        on_click=inspect_variation,
    )
    notes = {
        name: st.session_state.get("notebook_" + key + "_" + name, "")
        for name in ["hypothesis", "claim", "evidence", "limitation"]
    }
    export = {
        "schema_version": 1,
        "configuration": trial["config"]
        if trial
        else {"source": "verified recorded matched experiment"},
        "job_id": trial["job_id"] if trial else None,
        "result_references": {label: r["manifest"]["run_id"] for label, r in pair.items()},
        "comparison": summary,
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


def activity(advanced=False):
    key = "advanced" if advanced else "intermediate"
    st.header("Advanced · Evaluate and Create" if advanced else "Intermediate · Apply and Analyze")
    st.write(
        "Design a wording experiment on a fixed SO100 pick-and-place observation."
        if advanced
        else "Predict how changing the wording might affect tokens and actions, then test it on a fixed observation."
    )
    st.write(
        "Held constant: immutable SO100 checkpoint, episode 0/frame 0, both camera images, measured state, native processing, CPU seed 0 and initial inference noise. Baseline: "
        + CANONICAL_INSTRUCTION
    )
    with st.expander("Prepared observation and fixed controls", expanded=True):
        observation = read_observation(sample_path())
        for panel, (camera, image) in zip(st.columns(2), observation.images.items(), strict=True):
            panel.image(
                image,
                caption=camera.split(".")[-1] + " · recorded episode 0 / frame 0",
                width="stretch",
            )
        st.caption(
            "Both cameras, timestamp 0, task index 0 and the six measured state values belong to this same sample."
        )
        st.write("Measured state:", list(observation.state))
    notebook(
        "Your hypothesis" if advanced else "Before running: what do you predict will change?",
        key + "_hypothesis",
    )
    instruction = (
        notebook(
            "Author a pick-and-place instruction variation",
            key + "_instruction",
            "Carefully pick up the cube and place it inside the box.",
            False,
        )
        if advanced
        else GUIDED_INSTRUCTION
    )
    st.write("Variation to submit: " + instruction)
    st.caption(
        "Authoring changes the text input only. The supported setting remains SO100 recorded pick-and-place; task capability for new wording is not established. Use one line, 1–256 characters, without outer whitespace."
    )
    if st.button(
        "Run authored experiment" if advanced else "Run guided comparison", key="run_" + key
    ):
        try:
            submit_trial(key, instruction)
        except (ValueError, RuntimeError, PermissionError) as exc:
            st.error(present(str(exc)))
    if advanced:
        with st.expander("Record your conclusion"):
            notebook("Your claim", key + "_claim")
            notebook("Evidence from tokens and action differences", key + "_evidence")
            notebook("A limitation of your conclusion", key + "_limitation")
    owner = st.session_state.setdefault("job_owner", uuid.uuid4().hex)
    completed = _trial_manager().completed(owner, "experiment")
    choices = []
    for row in completed:
        cfg = read_json(_trial_manager().directory(row["run_id"]) / "config.json")
        if advanced or cfg.get("comparison_instruction") == GUIDED_INSTRUCTION:
            choices.append(row["run_id"])
    if choices:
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
            cfg = read_json(_trial_manager().directory(selected) / "config.json")
            cfg = {name: cfg[name] for name in JobConfig.__dataclass_fields__ if name in cfg}
            st.session_state["trial_" + key] = {
                "job_id": selected,
                "config": cfg,
                "fingerprint": sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
            }
    trial = st.session_state.get("trial_" + key)
    if trial and trial["config"]["comparison_instruction"] != instruction:
        st.warning(
            "Editing the draft leaves submitted runs unchanged. Run the new draft explicitly."
        )
    trial_feedback(key)
    if not advanced:
        if st.button("Open verified recorded comparison", key="open_guided_recording"):
            try:
                st.session_state["guided_recording_open"] = True
                open_recorded_pair()
            except ValueError as exc:
                st.session_state["guided_recording_open"] = False
                st.info(str(exc))
        if st.session_state.get("guided_recording_open"):
            show_comparison(open_recorded_pair(), "recorded_guided")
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
                    "Correct. Small, large or zero measured differences describe this prediction pair. Task success needs actual environment execution and a success signal."
                )
            else:
                st.info(
                    "The valid claim concerns predicted actions on this recorded input. There is no simulator outcome here, and one sample cannot establish general performance."
                )
        next_page("Experiments", "Authored experiment")
    else:
        next_page("Experiments", "Training and checkpoints")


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
    path = ROOT / "vla_visualizer" / relative
    content = path.read_text()
    node = next(
        (
            n
            for n in ast.walk(ast.parse(content))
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

    st.header("Developer View · Source and evidence")
    build_files = sorted(
        p
        for p in (ROOT / "vla_visualizer").rglob("*")
        if p.is_file() and p.suffix in {".py", ".html", ".css", ".js", ".json"}
    )
    digest = sha256(
        b"".join(p.relative_to(ROOT).as_posix().encode() + p.read_bytes() for p in build_files)
    ).hexdigest()
    st.code("Source build SHA256: " + digest, language=None)
    st.caption(
        "Git commit unavailable in this checkout. This build digest covers application source and component files; code below is read-only."
    )
    current = st.session_state.get("edu_stage")
    if st.session_state.get("developer_stage") not in STAGES and current in STAGES:
        st.session_state["developer_stage"] = current

    def select_source_stage():
        if st.session_state.get("learning_page") == "Explore a Model":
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
    st.write("Repository source: vla_visualizer/" + relative + " · " + function)
    st.code(source_excerpt(relative, function), language="python")
    with st.expander("Installed policy execution boundary"):
        import inspect
        from lerobot.policies.smolvla.modeling_smolvla import VLAFlowMatching

        method = (
            "denoise_step"
            if stage in {"action_state", "time_embedding", "conditioning", "expert", "velocity"}
            else "sample_actions"
            if stage in {"initial_noise", "solver_update", "loop_next", "actions"}
            else "embed_prefix"
        )
        st.write("LeRobot 0.6.1 · VLAFlowMatching." + method)
        st.code(inspect.getsource(getattr(VLAFlowMatching, method)), language="python")
    run = st.session_state.get("education_run")
    if run:
        data = run.read()
        st.caption(
            "Evidence source: the last opened dataset-inference capture. Source selection synchronizes with Explore / Inference; training events are shown in the Training view."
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
