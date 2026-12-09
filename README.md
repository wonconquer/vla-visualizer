# VLA Model Explorer and Visualizer

An interactive lab for following images and a language instruction through a
vision-language-action policy. Follow a real SmolVLA capture, then compare how
SmolVLA, OpenVLA and π₀ generate robot commands.

**Overview** connects a recorded LIBERO instruction and first command to the
starting and final scenes. **Beginner** explains the inputs and opens the measured
SmolVLA pipeline. **Intermediate** compares outputs under matched instructions
and offers a live SmolVLA activity on a simulated Panda. **Advanced** includes
authored experiments, a replanning comparison, and a LIBERO output-projection
training exercise. **Simulation** runs
the pretrained or student-trained policy on either supported LIBERO Spatial task
and compares matched rollouts. **Developer View** connects
pipeline stages to source excerpts and contains worker diagnostics.
See [VLA model activities](docs/VLA_MODEL_ACTIVITIES.md) for model provenance,
recording status, and the offline GPU capture commands.

## Streamlit Community Cloud

The app entry point is `app.py` at the repository root. Use `wonconquer/vla-visualizer`
on `main`, Python 3.12, and public visibility. For setup and verification,
see [Community Cloud deployment](docs/COMMUNITY_CLOUD.md).

The CPU requirements are in `requirements.txt`. The local CUDA lock remains in
`requirements.lock.txt`. The starter lessons and bundled captures open before
weights are downloaded. Model jobs can fetch their pinned public model files
when launched.

## Run the application

Use Linux x86_64 and Python 3.12. Work from this project directory. On a new machine:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --no-cache-dir pip==26.2.1 setuptools==81.0.0 wheel==0.46.3 packaging==25.0
.venv/bin/python -m pip install --no-cache-dir --no-build-isolation --require-hashes -r requirements.lock.txt
.venv/bin/python -m pip check
.venv/bin/streamlit run app.py
```

Do not overwrite an existing environment. Fresh installation in the restricted tool environment
has not been revalidated. The existing pinned environment can run on CPU; no Docker or GPU is
required for saved playback. Open the URL printed by Streamlit.

Open **Beginner → Inside SmolVLA** to inspect the bundled 10-iteration capture
without downloading weights. Hover or focus a token to preview it. Click or press
Enter to pin its representation.
**Information flow** is different from **Recorded invocation order**; animation speed is educational.

## Prepare actual inference

```bash
.venv/bin/python -m scripts.prepare_models baseline --allow-download --output outputs/model_preparation.json
.venv/bin/python -m scripts.job baseline
# Optional: add episode 1 to the bundled episode 0 and its two camera videos
.venv/bin/python -m scripts.prepare_so100 --episodes 0 1 --allow-download
```

Downloads use immutable revisions and repository-relative caches. Set `VLA_DOWNLOAD_MODELS=0` to keep jobs cache-only.
Dataset frame exploration requires an AV1-capable `ffmpeg` binary. Scenario/Instruction changes
and replay controls do not submit model jobs.

## Training and checkpoint evaluation

```bash
.venv/bin/python -m scripts.job training --training-steps 2 --receipt outputs/training_receipt.json
```

The experiment trains only the output projection, using native conditional flow matching and
actual recorded targets. A small delta references the immutable base; it is not a standalone
model and does not demonstrate improved performance. Use **Advanced → Training and checkpoints → Saved training checkpoint
→ Run inference with saved checkpoint** in the same UI session. Save the private session receipt
to reopen results after a restart. CLI evaluation commands are in the current launch guide.

One model job runs at a time. The recent primary-record window defaults to 20; evaluation retention defaults
to 60 with at most 3 attempts per checkpoint. Identical pending/completed evaluations are reused.
Older finished primary records are logically archived as new work is admitted; their paths,
checkpoints, playback and exports remain accessible. All retained records, including logical
archives, have a separate default limit of 200. The 4 GiB byte limit remains in force.
No artifact is automatically deleted or relocated.

## Tests and remaining work

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check vla_visualizer scripts tests
.venv/bin/python -m scripts.simulation_diagnostics --output outputs/simulation_diagnostics
```

Actual model and browser checks are opt-in. Read the launch guide for exact commands and evidence
scopes. Simulator integration is not considered complete until a genuine closed-loop run and
rendered video are produced on the target environment.
