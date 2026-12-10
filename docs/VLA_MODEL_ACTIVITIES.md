# VLA model activities

Overview uses the bundled SmolVLA/LIBERO Spatial task 0 run
`c9deec2b2edd44e9af77c1749ad778ee`. It shows the reset scene, the first
controller input the policy predicted and the simulator applied, and the scene
at step 79. LIBERO reported task success for that run. This is a recording.
Beginner uses a separate SO100 observation to teach the camera, instruction,
state, predicted target, and outcome distinction.

## Intermediate and Advanced

Use **Intermediate → Compare VLA models** to predict an effect of wording,
reveal the two outputs, and inspect the measured differences. The SmolVLA SO100
pair holds the two camera images, raw state, checkpoint, processors, seed, and
initial noise fixed. Joint targets use calibrated degrees and the gripper uses
percent. The replay records predictions for one observation. Use the LIBERO
live activity for applied actions and the environment's goal check.

Use **Advanced → Test replanning frequency** to hold the task, environment and
policy seed, canonical LIBERO instruction, checkpoint, CPU profile, and
execution budget fixed. Run with 10 and 50 applied commands before observing
the scene again. The app checks the reset image and policy identity before
showing the two run outcomes. Record a hypothesis, evidence, conclusion, and
limitation. A result on one task and seed describes those conditions.

## Model provenance

| Model | Checkpoint | Observation and output |
| --- | --- | --- |
| [SmolVLA](https://arxiv.org/abs/2506.01844) | [SO100](https://huggingface.co/Zekai-Chen/smolvla_so100_pickplace_ft_2cam/tree/77172eaffe82c0897945607bfe818b5b164eb57e), [LIBERO](https://huggingface.co/lerobot/smolvla_libero/tree/a24f1f380461b665158d52acd140152c79e8b36d) | Two cameras, text and robot state. SO100 predicted joint targets and LIBERO relative pose and gripper controls have different meanings and scales. |
| [OpenVLA](https://proceedings.mlr.press/v270/kim25c.html) | [OpenVLA 7B LIBERO Spatial](https://huggingface.co/openvla/openvla-7b-finetuned-libero-spatial/tree/962318cec55ac10993ff0f5f43eda9a270b4c873) | One agent camera and text. Seven generated IDs decode to one seven-component LIBERO command using the checkpoint's `libero_spatial` statistics. Values precede the environment gripper conversion. |
| [π₀](https://arxiv.org/abs/2410.24164) | [LeRobot π₀ LIBERO fine-tuned v044](https://huggingface.co/lerobot/pi0_libero_finetuned_v044/tree/45dcc8fc0e02601c8ccf0554fbd1d26a55070c1f) | Agent and wrist cameras, text, and eight state values. Ten native flow steps refine a 50 × 32 sample. The first seven channels are inspected and the checkpoint postprocessor decodes the 50 × 7 action chunk. |

The OpenVLA and π₀ activities share the same input source, the bundled first
observation from LIBERO Spatial task 0 demonstration episode 1401. See
[`demo.json`](../assets/training/libero_projection/demo.json) for the pinned
dataset revision, cameras, and checksums. This expert dataset frame and the
live simulator reset observation have different provenance. OpenVLA and π₀
consume different modalities, run different image transforms, and expose
different action domains. Compare output changes within each checkpoint.

- OpenVLA follows the [LIBERO image preprocessing](https://github.com/openvla/openvla/blob/main/experiments/robot/libero/libero_utils.py)
  and [model prompt, crop, and decoding](https://github.com/openvla/openvla/blob/main/experiments/robot/openvla_utils.py).
  The source RGB is already oriented as in training. The capture applies JPEG
  encoding/decoding, antialiased Lanczos resizing to 224 × 224, and a centered
  90%-area crop before the checkpoint image processor. It captures the suffix
  IDs returned by greedy generation inside the pinned native `predict_action`.
- π₀ uses the checkpoint's PaliGemma tokenizer, state normalizer, and action
  inverse normalizer. The 256 × 256 recorded images become float tensors,
  and LeRobot applies the checkpoint's native 224 × 224 resize and scaling.
  The absent camera slot is masked. A wrapper measures `x_t` and `v_t` at
  calls to `denoise_step` in the [LeRobot 0.6.1 solver](https://github.com/huggingface/lerobot/blob/v0.6.1/src/lerobot/policies/pi0/modeling_pi0.py).
  Both cases receive copies of the same seeded initial noise, and the trace
  records actual schedule times. Inference iteration and future command
  position are independent. Neither axis measures simulator time.

## Generate offline recordings

The lesson includes verified OpenVLA and π₀ recordings captured on an RTX A6000.
To regenerate them, use [`scripts/capture_compare_models.py`](../scripts/capture_compare_models.py).
Run it separately from the Streamlit deployment, with one explicit CUDA device
having BF16 support, at least 18 GiB of free memory, and a private cache.
Check both the GPU inventory and active jobs before choosing a device:

```bash
nvidia-smi --query-gpu=index,uuid,name,memory.free,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
```

The examples use `cuda:0` in the process. Set `CUDA_VISIBLE_DEVICES` to a
single available GPU UUID to map that device to `cuda:0`. Run the two models
sequentially. Model weights are
approximately 15 GB for OpenVLA and 7 GB for π₀. The app reads the selected
model's compact result only and never installs its runtime.

### Run both course captures on the lab host

From the project root, pass an idle GPU UUID from `nvidia-smi` to:

```bash
bash scripts/record_course_models.sh GPU-UUID
```

Replace `GPU-UUID` with the full UUID. This installs the private environments
and runs OpenVLA, then π₀, with the fixed instructions. It checks GPU use again
before each model starts. To run just one capture, append `openvla` or `pi0`.
For π₀, accept the
[PaliGemma terms](https://huggingface.co/google/paligemma-3b-pt-224) and, after
the π₀ environment has been installed, sign in privately in the lab terminal:

```bash
.venv-capture-pi0/bin/python -c 'from huggingface_hub import login; login(add_to_git_credential=False)'
```

If gated access stops
the run, retry with the same command after signing in. The runner reuses an
already validated course recording. Set `VLA_PI0_TOKENIZER_REVISION` if you
have already selected an immutable tokenizer snapshot.

New outputs go directly to `assets/education/model_recordings/openvla` and
`assets/education/model_recordings/pi0` after the native capture passes
validation. The runner leaves model weights in `.cache/model-captures` and
pip dependencies in the ignored virtual environments. Git staging and push
are separate steps.

### Run each capture manually

For OpenVLA, start with Python 3.10 and the
[upstream runtime versions](https://github.com/openvla/openvla/blob/main/pyproject.toml).
Install these in a separate GPU environment:

```bash
python3.10 -m venv .venv-capture-openvla
.venv-capture-openvla/bin/python -m pip install \
  torch==2.2.0 torchvision==0.17.0 transformers==4.40.1 tokenizers==0.19.1 \
  timm==0.9.10 accelerate==0.30.1 huggingface-hub==0.23.5 \
  sentencepiece==0.1.99 tensorflow-cpu==2.15.0 numpy==1.26.4 Pillow==10.3.0
.venv-capture-openvla/bin/python -m pip check
.venv-capture-openvla/bin/python -m scripts.capture_compare_models openvla \
  --device cuda:0 --cache .cache/model-captures/openvla \
  --output outputs/model-captures/openvla --allow-download
```

For π₀, use a separate Python 3.12 environment with CUDA-enabled Torch
and accept the
[PaliGemma terms](https://huggingface.co/google/paligemma-3b-pt-224)
on the Hub and authenticate privately with the Hub CLI. Resolve the approved
revision once and keep it with the capture provenance.

```bash
python3.12 -m venv .venv-capture-pi0
.venv-capture-pi0/bin/python -m pip install \
  --extra-index-url https://download.pytorch.org/whl/cu126 \
  torch==2.10.0+cu126 torchvision==0.25.0+cu126 \
  'lerobot[pi]==0.6.1' transformers==5.4.0 huggingface-hub==1.6.0
.venv-capture-pi0/bin/python -m pip check
VLA_PI0_TOKENIZER_REVISION=$(.venv-capture-pi0/bin/python -c \
  'from huggingface_hub import model_info; print(model_info("google/paligemma-3b-pt-224").sha)')
.venv-capture-pi0/bin/python -m scripts.capture_compare_models pi0 \
  --device cuda:0 --cache .cache/model-captures/pi0 \
  --pi0-tokenizer-revision "$VLA_PI0_TOKENIZER_REVISION" \
  --output outputs/model-captures/pi0 --allow-download
```

Commands default to cached snapshots unless `--allow-download` is supplied.
After a successful run, inspect `record.json` and its one or two PNGs. Verify
the generated outputs in a clean local Streamlit session before adding just
those files under `assets/education/model_recordings/openvla` or
`assets/education/model_recordings/pi0`. The loader checks revision,
observation identity, expected shapes and bounds. Keep weights, virtual
environments, caches, and worker logs outside the deployment commit.

## Run your own instruction on a lab GPU

The same CLI also accepts your own English instruction as a single line. Use
a second `--instruction` argument to compare wording on the same camera
observation and, for π₀, the same initial noise. The CLI saves this output in
a new directory under `outputs/local-model-inference`, checks the instruction
fits the model context, and writes token and action results to `record.json`.
It records the input text as supplied. OpenVLA lowercases it in its native
prompt and π₀ appends its tokenizer newline. The course loader rejects local
records even if they are copied to the course folder. Omit `--instruction`
entirely when generating the fixed lesson comparison.

```bash
.venv-capture-openvla/bin/python -m scripts.capture_compare_models openvla \
  --device cuda:0 --cache .cache/model-captures/openvla \
  --instruction 'Move the black bowl onto the plate.' \
  --output outputs/local-model-inference/openvla-bowl --allow-download

.venv-capture-pi0/bin/python -m scripts.capture_compare_models pi0 \
  --device cuda:0 --cache .cache/model-captures/pi0 \
  --pi0-tokenizer-revision "$VLA_PI0_TOKENIZER_REVISION" \
  --instruction 'Move the black bowl onto the plate.' \
  --output outputs/local-model-inference/pi0-bowl --allow-download
```

Both commands invoke a model and record fresh predictions for the pinned
LIBERO demonstration image. The in-app **Recorded inference** control opens
saved outputs. Neither operation updates the model or applies commands in a
simulator.

## Bounded fine-tuning paths

- **OpenVLA 7B LIBERO Spatial.** The
  [official OpenVLA fine-tuning script](https://github.com/openvla/openvla/blob/main/vla-scripts/finetune.py)
  loads the pinned checkpoint and uses PEFT LoRA. It learns to predict
  discretized action tokens with the native language-model loss. Its default
  dataset reader requires an RLDS dataset, and its checkpoint path can merge
  LoRA into a new full model, which requires extra disk space. For a smoke
  test, use a small local LIBERO Spatial training subset with action labels
  in the checkpoint convention, batch size 1 and only two optimizer steps.
  Keep the original Spatial action decoding statistics on both sides of the
  held-out comparison. Inspect the script's stop and save logic before
  launching the bounded run.
- **π₀ LIBERO fine-tuned v044.** The
  [LeRobot 0.6.1 π₀ training path](https://huggingface.co/docs/lerobot/v0.6.1/pi0#training)
  supports loading a local checkpoint and freezing the VLM with
  `train_expert_only`. The installed policy also defines LoRA targets for
  action-expert attention and state and action projections. Use a compatible
  local LeRobot LIBERO subset with two cameras, 8D state, and complete 50-step
  7D action targets from the same episode. Preserve the pinned preprocessor
  and postprocessor statistics. The native training objective learns the
  velocity target from a fixed labeled action chunk and sampled noise and
  time. It does not train on the ten intermediate solver outputs.

For either path, reserve a distinct episode before training and record its
hash. Confirm the pinned tensors loaded, record finite loss and gradients and
a measured update of trainable parameters, then reload the update. Compare
the actual before/after predictions with the same held-out pixels, instruction,
processors, and generation settings. For π₀ also reuse the exact initial noise.
Record outputs even if the decoded commands are unchanged. A change in
prediction alone does not establish improved task performance. Both training
paths are source-checked and await a GPU run and a separate training subset.

## Local verification

Run `python -m pytest -q` and `python -m streamlit run app.py` in the web
environment. Verify the Overview scene, Beginner route, model selector,
measured controls, and interpretation download. After adding both real
recordings, run `python -m pytest -q tests/test_model_activities.py` from a
clean checkout. Then open **Intermediate → Compare VLA models → Reveal
recorded outputs** locally and check all seven token positions for OpenVLA
and independent flow and action selectors for π₀. The CPU development run verified
actual SmolVLA inference, a two-step SO100 training job, and a fresh
checkpoint reload. The GPU captures ran separately in the lab terminal. OpenVLA
recorded seven generated tokens and seven decoded controls per instruction. π₀
recorded ten native flow iterations and a 50 × 7 action chunk per instruction.

The clean source copy opened the lessons, the measured SmolVLA comparison,
episode 0 frame 120, and on-demand simulation replay without a model cache.
Frame 120 has two camera images and a 50-action target verified against its
Parquet row. The CPU worker completed two optimizer steps using that frame.
The retry for episode 1 failed at Hugging Face DNS resolution.

The current local simulator attempt stopped at dependency import
(`ModuleNotFoundError: No module named 'libero'`). It produced no new frames or
policy actions. The bundled 79-step example remains available. The local host
did not expose a finite 3 GiB cgroup budget, so there is no before/after
policy-loading memory result for that deployment condition. The isolated
low-limit supervisor test exercised worker termination and confirmed that
recorded playback remained available. Interactive browser validation is
pending because the local runtime disallowed TCP socket creation.
