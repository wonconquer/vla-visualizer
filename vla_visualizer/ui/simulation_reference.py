"""Explore a bundled policy-stepped simulation, independently of this session's live worker."""

from pathlib import Path

import streamlit as st

from vla_visualizer.config import ROOT
from vla_visualizer.execution.jobs import read_json


def render_reference(*, expanded=False) -> bool:
    directory = ROOT / "assets/education/libero_reference"
    manifest = directory / "record.json"
    if not manifest.is_file():
        return False
    with st.expander("Recorded example · explore a LIBERO simulation", expanded=expanded):
        record = read_json(manifest)
        st.write(
            "This course recording shows one previous SmolVLA run. Move between captured scenes "
            "to see the controller commands applied since the preceding displayed scene."
        )
        st.write(record["instruction"].capitalize() + ".")
        st.caption(
            f"{record['suite']} · task {record['task_id']} · seed {record['seed']} · "
            f"{record['model']} @ {record['revision'][:12]}"
        )
        st.video(str(directory / "rollout.mp4"))
        goal = {True: "Reached", False: "Not reached", None: "Unknown"}[record["task_success"]]
        st.caption(
            f"Recorded run {record['run_id']} · {record['control_steps']} control steps · "
            f"Stop reason: {record['termination'].replace('_', ' ')} · Goal: {goal}"
        )
        frames = {f["control_step"]: f for f in record["frames"]}
        numbers = list(frames)
        step = st.select_slider(
            "Recorded scene at control step",
            options=numbers,
            value=numbers[0],
            key="example_libero_step",
        )
        frame = frames[step]
        image, commands = st.columns([1, 1.45])
        image.image(
            str(directory / Path(frame["file"]).name),
            width="stretch",
            caption=f"Agent camera · simulator time {frame['simulator_time']:.3f} s",
        )
        if step == 0:
            commands.write(
                "Initial scene after reset and settling. The policy has not yet applied an action."
            )
        else:
            previous = numbers[numbers.index(step) - 1]
            commands.markdown(f"**Applied commands · steps {previous + 1}–{step}**")
            rows = [
                {
                    "Step": s["simulator_control_step"],
                    "Input at step": s["observation_control_step"],
                    **dict(zip(record["action_names"], s["applied_action"], strict=True)),
                }
                for s in record["steps"][previous:step]
            ]
            commands.dataframe(rows, hide_index=True, width="stretch")
            commands.caption(
                "Each row is one controller input: relative hand translation and rotation plus gripper."
            )
        st.download_button(
            "Download recorded commands and run details",
            manifest.read_bytes(),
            file_name="libero-recorded-run.json",
            mime="application/json",
            key="download_libero_example",
            on_click="ignore",
        )
    return True
