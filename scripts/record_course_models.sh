#!/usr/bin/env bash
# Run the fixed course comparison on one explicitly selected research GPU.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

gpu=${1:-}
selection=${2:-both}
if [[ ! "$gpu" =~ ^GPU-[[:xdigit:]]{8}-[[:xdigit:]]{4}-[[:xdigit:]]{4}-[[:xdigit:]]{4}-[[:xdigit:]]{12}$ ]] ||
   [[ "$selection" != both && "$selection" != openvla && "$selection" != pi0 ]] ||
   (( $# > 2 )); then
    echo "Usage: bash scripts/record_course_models.sh GPU-UUID [both|openvla|pi0]" >&2
    exit 2
fi

check_gpu() {
    local processes free
    if ! free=$(nvidia-smi --id="$gpu" --query-gpu=memory.free --format=csv,noheader,nounits) ||
       ! processes=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader); then
        echo "Cannot query the GPU from this shell. Run this command in a lab terminal with working nvidia-smi." >&2
        exit 2
    fi
    if [[ ! "$free" =~ ^[0-9]+$ ]] || (( free < 18432 )) || grep -Fxq -- "$gpu" <<< "$processes"; then
        echo "Select an idle GPU with at least 18 GiB free. Requested: $gpu." >&2
        exit 2
    fi
    echo "Selected GPU $gpu with $free MiB free."
}

record() {
    local model="$1" py output="assets/education/model_recordings/$1" revision
    local -a extra=()
    if [[ -e "$output" || -L "$output" ]]; then
        python3 - "$model" <<'PY'
import sys
from vla_visualizer.data.model_recordings import MODELS, load_model_recording

model = next(name for name, (slug, _) in MODELS.items() if slug == sys.argv[1])
recording = load_model_recording(model)
if recording is None:
    raise SystemExit("The existing course directory has no record.json. Review it before retrying.")
print(f"Already present and valid: {recording[0] / 'record.json'}")
PY
        return
    fi
    check_gpu
    if [[ "$model" == openvla ]]; then
        py=.venv-capture-openvla/bin/python
        [[ -x "$py" ]] || python3.10 -m venv .venv-capture-openvla
        "$py" -m pip install \
            torch==2.2.0 torchvision==0.17.0 transformers==4.40.1 tokenizers==0.19.1 \
            timm==0.9.10 accelerate==0.30.1 huggingface-hub==0.23.5 \
            sentencepiece==0.1.99 tensorflow-cpu==2.15.0 numpy==1.26.4 Pillow==10.3.0
    else
        py=.venv-capture-pi0/bin/python
        [[ -x "$py" ]] || python3.12 -m venv .venv-capture-pi0
        "$py" -m pip install --extra-index-url https://download.pytorch.org/whl/cu126 \
            torch==2.10.0+cu126 torchvision==0.25.0+cu126 \
            'lerobot[pi]==0.6.1' transformers==5.4.0 huggingface-hub==1.6.0
        revision=${VLA_PI0_TOKENIZER_REVISION:-}
        if [[ -z "$revision" ]]; then
            revision=$("$py" -c 'from huggingface_hub import model_info; print(model_info("google/paligemma-3b-pt-224").sha)')
        fi
        extra=(--pi0-tokenizer-revision "$revision")
    fi
    "$py" -m pip check
    check_gpu
    CUDA_VISIBLE_DEVICES="$gpu" "$py" -m scripts.capture_compare_models "$model" \
        --device cuda:0 --cache ".cache/model-captures/$model" \
        --output "$output" --allow-download "${extra[@]}"
}

case "$selection" in
    both) record openvla; record pi0 ;;
    *) record "$selection" ;;
esac
