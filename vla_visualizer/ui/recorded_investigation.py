"""An authored evaluation of two matched, saved SmolVLA action chunks."""

from hashlib import sha256
import json
from math import isfinite

import altair as alt
import pandas as pd
import streamlit as st

from vla_visualizer.ui.presentation import present


@st.cache_data(show_spinner=False)
def _recording():
    from vla_visualizer.inference.comparison import compare_runs
    from vla_visualizer.ui.learning import open_recorded_pair

    pair = open_recorded_pair()
    matched = compare_runs(**pair)
    units = {row["dimension"]: row["unit"] for row in matched["differences_by_dimension"]}
    return (
        matched,
        units,
        pair["baseline"]["capture"]["actions"],
        pair["variation"]["capture"]["actions"],
    )


def evaluate_window(baseline, variation, column, first, last, threshold):
    """Use 1-based inclusive steps and a strictly greater-than threshold."""
    if len(baseline) != len(variation) or not 1 <= first <= last <= len(baseline):
        raise ValueError("Choose a common step window within both recordings.")
    if not isfinite(threshold) or threshold < 0:
        raise ValueError("The threshold must be finite and nonnegative.")
    rows = []
    for step in range(first, last + 1):
        a, b = baseline[step - 1][column], variation[step - 1][column]
        difference = abs(b - a)
        rows.append(
            {
                "step": step,
                "baseline": a,
                "variation": b,
                "absolute_difference": difference,
                "exceeds_threshold": difference > threshold,
            }
        )
    peak = max(rows, key=lambda row: row["absolute_difference"])
    return {
        "steps_above": sum(row["exceeds_threshold"] for row in rows),
        "steps_examined": len(rows),
        "peak_difference": peak["absolute_difference"],
        "first_peak_step": peak["step"],
        "steps": rows,
    }


def _plot(result, threshold, unit):
    samples = alt.Chart(pd.DataFrame(result["steps"]))
    x = alt.X(
        "step:Q",
        title="Predicted action step",
        scale=alt.Scale(zero=False),
        axis=alt.Axis(tickMinStep=1),
    )
    y = alt.Y("absolute_difference:Q", title=f"Absolute difference ({unit})")
    trace = samples.mark_line(color="#155e55", point=True).encode(
        x=x,
        y=y,
        tooltip=[
            alt.Tooltip("step:Q", title="Step"),
            alt.Tooltip("baseline:Q", format=".4f"),
            alt.Tooltip("variation:Q", format=".4f"),
            alt.Tooltip("absolute_difference:Q", title="Absolute difference", format=".4f"),
        ],
    )
    reference = (
        alt.Chart(pd.DataFrame({"threshold": [threshold]}))
        .mark_rule(color="#974827", strokeDash=[6, 4])
        .encode(y="threshold:Q")
    )
    st.altair_chart((trace + reference).properties(height=205), use_container_width=True)


def render_recorded_investigation():
    from vla_visualizer.ui.learning import notebook

    st.subheader("Design a test for a wording change")
    st.write(
        "Choose what would count as a meaningful change in a predicted action. "
        "These two recorded runs use the same SmolVLA checkpoint, camera images, robot state "
        "and initial noise. Only the instruction changes."
    )
    try:
        matched, units, baseline, variation = _recording()
    except (OSError, ValueError) as exc:
        st.error("The recorded investigation could not be verified. " + present(str(exc)))
        return

    left, right = st.columns(2)
    left.markdown("**Baseline instruction**  \n" + matched["baseline_instruction"])
    right.markdown("**Variation instruction**  \n" + matched["variation_instruction"])
    st.caption("To test your own instruction wording, open the live experiment and run the model.")
    hypothesis = notebook(
        "Your hypothesis · Which output do you expect to change, and why?",
        "recorded_investigation_hypothesis",
    )

    output_control, window_control, threshold_control = st.columns([1, 1.25, 1])
    dimensions = list(units)
    dimension = output_control.selectbox(
        "Action output",
        dimensions,
        index=1,
        format_func=lambda key: key.replace("_", " ").title(),
        key="recorded_output",
    )
    first, last = window_control.slider(
        "Action steps (inclusive)",
        1,
        len(baseline),
        (1, len(baseline)),
        key="recorded_steps",
    )
    unit = units[dimension]
    short_unit = "percentage points" if dimension == "gripper" else "degrees"
    threshold = threshold_control.number_input(
        f"Difference threshold ({short_unit})",
        min_value=0.0,
        value=1.0,
        step=0.1,
        format="%.3f",
        key=f"recorded_threshold_{short_unit}",
    )
    result = evaluate_window(
        baseline, variation, dimensions.index(dimension), first, last, threshold
    )
    output = dimension.replace("_", " ")
    evidence = (
        f"The absolute difference in {output} targets exceeded {threshold:g} {short_unit} at "
        f"{result['steps_above']} of {result['steps_examined']} selected steps. "
        f"The largest difference was {result['peak_difference']:.3f} {short_unit} "
        f"at step {result['first_peak_step']}."
    )
    st.markdown("**Measured evidence**")
    st.write(evidence)
    _plot(result, threshold, short_unit)
    st.caption(
        "Dots show the absolute difference between the two predicted targets. "
        "The dashed line marks your threshold. A point exactly on the line does not exceed it."
    )
    with st.expander("Inspect the paired values by step"):
        st.dataframe(pd.DataFrame(result["steps"]), hide_index=True, use_container_width=True)
        st.caption(
            f"Baseline and variation show target values in {'gripper percent' if dimension == 'gripper' else 'degrees'}."
        )

    criterion = {
        "dimension": dimension,
        "unit": unit,
        "first_step": first,
        "last_step": last,
        "step_numbering": "1-based, inclusive",
        "threshold": threshold,
        "rule": "abs(variation - baseline) > threshold",
    }
    source = {
        key: matched[key]
        for key in (
            "baseline_capture_id",
            "variation_capture_id",
            "baseline_instruction",
            "variation_instruction",
            "checkpoint",
            "revision",
            "sample_identity",
            "seed",
            "device",
            "initial_noise_sha256",
        )
    }
    fingerprint = sha256(json.dumps([source, criterion], sort_keys=True).encode()).hexdigest()[:12]
    claim = notebook(
        "Your claim · Does the evidence support your hypothesis? Cite a step.",
        f"recorded_claim_{fingerprint}",
    )
    st.caption(
        "These targets come from one observation. The recordings contain no executed actions or task outcomes."
    )
    limitation = notebook(
        "Your limitation · What would you need to test before generalizing?",
        f"recorded_limitation_{fingerprint}",
    )
    report = {
        "activity": "Evaluate two recorded SO100 predictions",
        "source": source,
        "criterion": criterion,
        "hypothesis": hypothesis,
        "claim": claim,
        "evidence": evidence,
        "measurements": result,
        "limitation": limitation,
        "simulator_control_steps": 0,
        "task_success": None,
    }
    st.download_button(
        "Download this investigation",
        json.dumps(report, indent=2, allow_nan=False),
        file_name=f"recorded-investigation-{fingerprint}.json",
        mime="application/json",
        key="download_recorded_investigation",
        on_click="ignore",
    )
