# Simulation and learning navigation

## Application routes from the December 9 verification

- For the deployment revision's six-page navigation, see the [Community Cloud guide](COMMUNITY_CLOUD.md).
- **Start Here** introduces VLA models and includes the Beginner knowledge check.
- **Explore a Model** pairs a recorded SO100 observation and instruction with the measured gripper target from the selected capture. The capture retains its own sample and instruction. Open the recorded 10-iteration loop to inspect captured values in the pipeline.
- **Simulation** places the LIBERO Spatial task selector (tasks 0 and 1), **Run simulation**, **Recheck**, and the scene in one row. Live frames carry the active run identity. Saved playback carries the original run identity, executed control steps, stop reason, and task outcome. These are independent of the worker's completion status.
- **Experiments** contains the Intermediate guided comparison, Advanced authored experiment, and training/checkpoint workflows. When a new trial runs, the previous displayed measurement retains its submitted instruction and run ID.
- **Developer View** opens from the sidebar on every route. It contains source inspection, resource limits, and session receipt controls. Keep session receipts private.

## Current host launch

Run from the ECE525 project root. This checkout supplies the server-specific baseline settings in a shell file.

```bash
source outputs/phase5/validation_environment.sh
"$VLA_VALIDATION_PYTHON" -m scripts.serve
```

The app uses port 7860 on loopback by default. The app and SO100 worker use the existing validation interpreter. Simulation readiness and the supervisor both select the exact `VLA_SIM_PYTHON` entry point when set, otherwise the project's `.venv-sim/bin/python` when present, otherwise the app interpreter. The check runs the selected executable as a subprocess. Two virtual environments can share the same symlink target and still have different package sets.

## Prepare and validate the simulation worker

Use a network-enabled shell with access to PyPI and Hugging Face. Keep the following packages in the project-owned simulation environment. The application does not need these packages for SO100 inference or training.

```bash
source outputs/phase5/validation_environment.sh
python3.12 -m venv .venv-sim
export VLA_SIM_PYTHON="$PWD/.venv-sim/bin/python"
export VLA_SIM_MODEL_CACHE="$PWD/.cache/libero/hub"
"$VLA_SIM_PYTHON" -m pip install --no-cache-dir pip==26.2.1 setuptools==81.0.0 wheel==0.46.3 packaging==25.0
"$VLA_SIM_PYTHON" -m pip install --no-build-isolation --require-hashes -r requirements.lock.txt
"$VLA_SIM_PYTHON" -m pip install -c deploy/baseline-constraints.txt -r deploy/requirements-simulation.txt
"$VLA_SIM_PYTHON" -m pip check
"$VLA_VALIDATION_PYTHON" -m scripts.prepare_assets --allow-download
"$VLA_SIM_PYTHON" -m scripts.render_probe --output outputs/libero_local/render_probe.json
```

The asset preparer starts from the selected task's scene, object and fixture XML files. It follows their file references at the pinned asset revision and applies a 64 MiB download limit. A supplied reviewed manifest can override the inferred file list. The actual reset is the test of whether the assets are sufficient. The synthetic MuJoCo probe only selects a candidate backend.

Set `MUJOCO_GL` to the backend that passed the probe. The commands below show EGL.

```bash
export MUJOCO_GL=egl
"$VLA_SIM_PYTHON" -m scripts.simulation_diagnostics --reset-only --output outputs/libero_local/scene
"$VLA_VALIDATION_PYTHON" -m scripts.prepare_models simulation --allow-download \
  --output outputs/libero_local/model_files.json
"$VLA_SIM_PYTHON" -m scripts.simulation_diagnostics --output outputs/libero_local/closed_loop
"$VLA_VALIDATION_PYTHON" -m scripts.serve
```

The reset-only test saves `first_scene.png` from the genuine task and reports both camera shapes and the controller. The full diagnostic runs a 20-control-step, seed-0 CPU episode with replanning after 10 actions if prerequisites pass. For the web check, select **Simulation → Recheck → Run simulation**. Review the active run ID and use the resulting video and frame slider, then check the applied-action subset against the selected inference.

The target is LeRobot 0.6.1 with hf-libero 0.1.4, robosuite 1.4.0 and MuJoCo 3.3.7. The pinned policy is `lerobot/smolvla_libero@a24f1f380461b665158d52acd140152c79e8b36d`; assets are `lerobot/libero-assets@0b3ea86be5fe169d0fd036ae63d1070ec09e90f6`. LeRobot's observation and processor code maps `agentview_image` and `robot0_eye_in_hand_image` to checkpoint cameras 1 and 2, flips height and width, and produces 8 state values (end-effector position, axis-angle orientation, and two gripper positions). The checkpoint defines 7 actions. The declared controller is Panda relative OSC pose at 20 Hz, using its native translation/rotation scaling and gripper convention. The worker checks the actual dimensions and controller after setup. [LeRobot LIBERO documentation](https://huggingface.co/docs/lerobot/libero), [checkpoint metadata revision](https://huggingface.co/lerobot/smolvla_libero/commit/a24f1f380461b665158d52acd140152c79e8b36d), [pinned asset revision](https://huggingface.co/datasets/lerobot/libero-assets/commit/0b3ea86be5fe169d0fd036ae63d1070ec09e90f6).

## December 9 verification

The isolated environment contained only pip. The application interpreter had LeRobot 0.6.1 and Streamlit 1.50.0, and also lacked hf-libero, robosuite and MuJoCo. Both environments point to the same underlying Python binary. The readiness change fixes the false interpreter equivalence; preparing the missing distribution files is a separate prerequisite.

- Installation stopped at `[Errno -2] Name or service not known`, followed by `No matching distribution found for lerobot==0.6.1`. The package is published on PyPI. [LeRobot 0.6.1 release](https://pypi.org/project/lerobot/0.6.1/)
- Asset and checkpoint acquisition stopped at `httpx.ConnectError: [Errno -3] Temporary failure in name resolution`.
- Stage 1 import failed with `ModuleNotFoundError: No module named 'libero'`. Both backend probes failed to import `mujoco`. Stage 1 did not reach task reset. Stage 2 job `88926515bfcc4cbf95339e98cbfc5dbb` reached the selected simulation interpreter and failed its preflight. It produced zero control steps and no rollout frame or video. Task success is unavailable.
- Stage 3 was blocked. Streamlit could not create a socket, with `PermissionError: [Errno 1] Operation not permitted`. The browser driver also reported `No module named 'playwright'`. No browser screenshot or visual verification is available from this run.
- The AppTest interaction launched an actual two-step SO100 training job `ad2893eaceec45fea1061cded224b663`. It then loaded that saved delta in a fresh evaluation worker `eb49856d682742e593c2a48971e0e5fc`. Both started with the recent primary window at 20/20. The canonical prediction matched with maximum absolute difference 0.0. The saved checkpoint probe also matched with maximum absolute difference 0.0 at `rtol=0, atol=1e-6`. A repeated evaluation click reused the result. Guided experiment `2a613dfc0d434981becf9214cf874365` and authored experiment `786a4fc44eaf4fc3af4214c16b3b70fc` used actual matching inputs and initial noise.

The historic 20-record rejection occurred at admission before worker launch or checkpoint load. The current policy has a recent-primary window of 20, a total retained-record cap of 200, an evaluation cap of 60, and three attempts per checkpoint. Old terminal primary records are archived logically and continue to count toward total records and bytes. Existing checkpoint files were preserved. See [the retention diagnosis](JOB_RETENTION_FIX.md) and [the previous evaluation diagnosis](ENGLISH_RUNTIME_FIXES.md#job-count-diagnosis-and-bounded-policy).

```bash
source outputs/phase5/validation_environment.sh
"$VLA_VALIDATION_PYTHON" -m pytest -q
ECE525_FINAL_REAL=1 ECE525_VALIDATION_DIR=outputs/local_learning_validation \
  "$VLA_VALIDATION_PYTHON" -m pytest -q tests/test_final_real.py tests/test_job_retention.py
"$VLA_VALIDATION_PYTHON" -m scripts.verify_final_browser --execute \
  --artifact-root outputs/jobs --output outputs/local_browser_validation
```

The validation folder for this change is `outputs/simulation_navigation/`. It contains the readiness reports for both interpreters, install and download logs, stage diagnostics, simulation worker preflight, actual training/evaluation output references and browser blocker. AppTest verifies the server-side interaction. The Playwright driver covers actual hover, focus, pinning, navigation, training, checkpoint evaluation and simulator playback when a browser and server are available.
