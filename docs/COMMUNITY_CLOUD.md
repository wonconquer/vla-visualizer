# Deploy on Streamlit Community Cloud

Use the public repository `wonconquer/vla-visualizer`, branch `main`, and the
root file `app.py`. In Advanced settings select Python 3.12. In the app's
Sharing settings, keep **This app is public and searchable**. Public repositories
use public visibility by default. The initial app launch needs no Streamlit
secrets. [Community Cloud deployment](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
and [sharing settings](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app).

## Reproduce locally

Use Python 3.12 on Linux x86-64. A clean checkout uses the same CPU requirements
as Community Cloud. The existing local CUDA lock remains available in
`requirements.lock.txt`.

```bash
python3.12 -m venv .venv-cloud
source .venv-cloud/bin/activate
python -m pip install -r requirements.txt
python -m pip check
streamlit run app.py
```

Streamlit will provide its own app URL. The bundled lessons, model architecture,
recorded instruction comparison and captured inference do not require any model
download, lab path, SSH session, or dataset cache. In **Beginner**, scroll to
**Inside SmolVLA** to inspect the bundled 10-iteration capture. Hover or focus a
token to preview it. Click or press Enter to pin its measurement.
**Intermediate** opens a recorded comparison immediately, and
**Advanced → Design a test on recorded actions** can calculate a threshold
comparison and export the evidence without launching a model job.

Explicit SO100 inference, training and experiment jobs can download the pinned
public model files into a local runtime cache on first use. Jobs retain their
existing time, storage and concurrency limits. Use `VLA_DOWNLOAD_MODELS=0` for
cache-only operation. The recorded views remain usable if a model download or job
fails. Share no private session receipts. Runtime files may be lost on restart.

## Run LIBERO Spatial task 0

The root `requirements.txt` includes the simulator runtime from
`deploy/requirements-simulation.txt`. Community Cloud installs the CPU wheels
and uses the app's Python for the simulator worker by default. The root
`packages.txt` supplies FFmpeg, Graphviz, Mesa's headless libraries, and the
build tools for native dependencies. The installation uses LeRobot 0.6.1,
hf-libero 0.1.4, robosuite 1.4.0 and MuJoCo 3.3.7.
[Community Cloud dependency files](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies).

In **Simulation**, select **Run simulation** to verify the worker imports and
headless renderer. CPU runs try OSMesa first and EGL second unless the operator
sets `MUJOCO_GL`. The first run with an empty cache prepares the pinned LIBERO
Spatial task 0 assets, SmolVLA checkpoint, and backbone/tokenizer configuration.
The worker tests the actual task with both cameras in a separate process before
loading the policy. On CPU it disables Numba JIT before importing robosuite.
On the pinned CPU stack, the first controller reset under OSMesa could terminate
with SIGSEGV inside the LLVM optimizer even when the simple renderer probe passed.
If a candidate fails, automatic selection tests the next available backend.
The worker then resets the task and runs the requested rollout. The page and its
**Recheck** button only read readiness. Warm runs reuse the local cache.
Runtime cache loss triggers preparation on the next explicit run. The cache
defaults are `.cache/libero/assets` and `.cache/libero/hub`. Set
`VLA_DOWNLOAD_MODELS=0` for offline use with a pre-populated cache. Worker
diagnostics identify the first failing stage. A session that completes an
episode can play that run's rendered video in **Simulator scene**.

The Simulation page also includes a bundled policy rollout under **Recorded
example**. Visitors can inspect the camera frames and applied commands without
starting a worker. The caption identifies the original run and task outcome.

For a failure, open **Developer details** for the affected run. `task_render_probe.json`
reports the backend tested, child exit code and captured diagnostics.
The run ZIP contains `worker.log`. A Linux worker exit of `-11` means
`SIGSEGV`. On an older deployment (commit `5161a4b`), set the top-level
Community Cloud app setting `NUMBA_DISABLE_JIT = "1"` in **Secrets** and restart
the app to try the CPU workaround. **Recheck** only refreshes readiness.

After installing the Python and system packages above, these commands use the
same interpreter for preparation, probing, and rollout:

```bash
python -m pip check
python -m scripts.render_probe --cpu --output outputs/cloud_sim/render_probe.json
python -m scripts.prepare_assets --allow-download
python -m scripts.simulation_diagnostics --reset-only --output outputs/cloud_sim/scene
python -m scripts.prepare_models simulation --allow-download --output outputs/cloud_sim/model_files.json
python -m scripts.simulation_diagnostics --output outputs/cloud_sim/rollout
```

The scene diagnostic saves `first_scene.png` after a successful genuine reset.
The final diagnostic attempts 20 simulator control steps with up to 10 actions
between policy requests. In a fresh public browser session, select **Simulation
→ Run simulation**, then verify that the playback, control steps and task
outcome belong to the resulting run. Check the Community Cloud build and app
logs if installation or execution fails.

The lab's recorded CPU runs sampled about 3 GiB of peak process-group memory
for checkpoint inference and about 4.9 GiB for two-step training. These
measurements used the existing lab PyTorch build. They establish no memory
requirement or successful run on Community Cloud. If a public job stops,
check the app and worker logs for its first failure.
