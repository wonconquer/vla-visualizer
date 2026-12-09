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

## Run a LIBERO Spatial task

The root `requirements.txt` includes the simulator runtime from
`deploy/requirements-simulation.txt`. Community Cloud installs the CPU wheels
and uses the app's Python for the simulator worker by default. The root
`packages.txt` supplies FFmpeg, Graphviz, Mesa's headless libraries, and the
build tools for native dependencies. The installation uses LeRobot 0.6.1,
hf-libero 0.1.4, robosuite 1.4.0 and MuJoCo 3.3.7.
[Community Cloud dependency files](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies).

In **Intermediate → Run a LIBERO instruction**, select task 0 (bowl between
the plate and the ramekin) or task 1 (bowl next to the ramekin), edit the
instruction, and select **Run in Simulation**. Each task has an official
initial scene and a goal that LIBERO checks. The text goes to the policy
tokenizer. A new sentence can change behavior, while the selected task still
determines success. Each policy request uses fresh observations from the Panda.
The two tasks share the same verified asset files.

In **Advanced → Train a LIBERO policy**, train the seven physical rows of the
SmolVLA output projection on one recorded LIBERO expert example. The browser
worker reuses frozen features from the pinned model, fits the head for one to
three updates, and saves a small delta. Select **Use this checkpoint in
Simulation**, start a rollout, then select **Run matching pretrained policy**
to evaluate both sequentially on the same settings. The comparison requires
matching initial camera frames. The SO100 activities use a different robot,
checkpoint, camera mapping, normalization and action space.

On an empty cache, the worker prepares the pinned assets, policy and tokenizer.
CPU execution disables Numba JIT and tests OSMesa and EGL unless the operator
sets `MUJOCO_GL`. In the compact profile, both cameras are verified during the
rollout's first reset. For a catchable rendering error before the first frame or
action, an unpinned worker can retry an available alternate backend. For hosts
where a native driver crash (for example SIGSEGV) prevents that retry, set
`VLA_SIM_VERIFY_RESET=1` to test the actual reset in isolated processes first.
**Recheck** reads readiness. The runtime caches default to
`.cache/libero/assets` and `.cache/libero/hub`. With a pre-populated cache
use `VLA_DOWNLOAD_MODELS=0` for offline execution.

The Simulation page also includes a bundled policy rollout under **Recorded
example**. Visitors can inspect the camera frames and applied commands without
starting a worker. The caption identifies the original run and task outcome.

For a failure, open **Developer details** for the affected run. `stages.json`
records the rollout stage and `render_probe.json` records the primitive rendering test.
When isolated reset verification is enabled, `task_render_probe.json` gives the
backend, child exit code, and diagnostics.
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

## Live CPU simulation on a small host

The default compact CPU profile runs fresh SmolVLA inference on both simulator cameras
and applies the seven predicted robot controls to LIBERO. It loads the pinned
checkpoint with its original BF16 and FP32 weights, uses two inference threads,
and renders from working copies of surface textures capped at 256 pixels per side.
The robot, collision meshes, 20 Hz control, official initial state and two 256 × 256
camera observations are retained. The texture change and precision can change the
trajectory. Run details include the precision and each texture size.

The compact worker caps sampled RSS at 2250 MiB and honors a lower configured limit. The supervisor also
monitors available Linux container memory budgets and may stop the worker to keep
the interface running. Actual limits vary by host. To use the original full-size
textures and FP32 policy on a machine with more RAM, set
`VLA_SIM_CPU_PROFILE=reference`. The compact profile uses LeRobot's soft reset
with the official initial state and the same settling actions.

From a fresh browser session, select **Simulation → Recheck → Run simulation**.
The default CPU run uses seed 0, up to 100 control steps, and **Fast demo · 50 actions**.
Each request produces a 50-action chunk. Choose **Frequent replanning · 10
actions** to react to new camera observations more often. Both modes keep the
same control rate. The run stops early if LIBERO reports success. Confirm that the displayed video carries the new run ID.
The **Recorded example** is a separate historical run.

In Community Cloud logs, match the `LIBERO <run-prefix>` lines to the new run.
The terminal line reports the worker outcome, elapsed time, policy requests,
executed steps, native task success, saved-video status, and whether the pinned
model files were already present at preflight. It includes the sampled peak
worker-group RSS and the sampled peak of the launcher, supervisor and worker
group combined. The launcher is Streamlit for a browser-submitted run. Summed
RSS can count shared pages more than once. Video playback still needs a browser
check. For failures, see the last phase, `resource_limit.json` when present,
and the run's `worker.log`. An OOM kill can stop a worker before the next sample.

To download the execution record, open **Developer details**, select **Prepare
run download (ZIP)**, then **Download completed artifacts (ZIP)**. The exported
`status.json` includes job wall time and available memory samples. For a CPU
run, inspect `peak_group_rss_kib_sampled` (worker group) and
`peak_launcher_stack_rss_kib_sampled` (also includes the launcher and supervisor).
`rollout.json` records simulator time and inference durations. Its wall timer
starts after preparation. For short training runs, `largest_worker_process_rss_kib`
gives the Linux high-water mark for the largest worker process even when the
process exits between samples. `simulation_setup.json` records preparation stage
durations and `initial_preflight.json` identifies files already in cache.
A historical run only has the measurements collected by its original worker.

To exercise the lower limit in an isolated local session, use a temporary
artifact directory and a per-command environment override:

```bash
VLA_MAX_RSS_MB=256 VLA_ARTIFACT_DIR=outputs/memory_limit_check streamlit run app.py
```

Start a live CPU run, confirm that it stops with a memory-budget notice,
then open Overview and the Recorded example in the same session. Stop this
test server and launch normally to restore the default worker limit. Run this
check after the normal CPU environment passes its dependency checks.
