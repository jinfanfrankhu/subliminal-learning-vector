#!/usr/bin/env bash
# Run in an activated environment with requirements.txt installed.
set -euo pipefail

usage() {
    printf 'Usage: %s [MODEL_DIR [NEW_OUTPUT_DIR]]\n' "$0"
    printf '%s\n' 'Paths are relative to the calling directory. Defaults are ./model and a new timestamped directory.'
}
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    usage
    exit 0
fi
if (( $# > 2 )); then
    usage >&2
    exit 2
fi

unset CDPATH
src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
model=${1:-model}
out=${2:-reproduction-$(date -u +%Y%m%dT%H%M%SZ)-$$}
[[ $model == /* ]] || model="$PWD/$model"
[[ $out == /* ]] || out="$PWD/$out"

# An existing destination, including an empty directory or symlink, is never reused.
if [[ -e $out || -L $out ]]; then
    printf 'Refusing to overwrite %s\n' "$out" >&2
    exit 1
fi
mkdir -p "$(dirname -- "$out")"
mkdir "$out"
cd -- "$out"
printf 'Writing results to %s\n' "$PWD"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1 MPLBACKEND=Agg MPLCONFIGDIR="$PWD/.matplotlib"

cp "$src/qwen4b.csv" .
python "$src/test_pilot.py" -v 2>&1 | tee tests.txt
python "$src/reflection_checks.py" | tee reflection_checks.txt
python "$src/steered_finetune.py" --torch | tee steering_checks.txt
python "$src/fetch_model.py" "$model"
python "$src/validate.py" "$model" | tee validation.txt

python "$src/pilot.py" "$model" | tee primary.log
python "$src/followup.py" "$model" | tee followup.log
python "$src/analyze.py" > primary.txt
python "$src/analyze.py" followup.csv > secondary.txt
python "$src/audit.py" > audit.txt
python "$src/check_artifacts.py" | tee artifact_checks.txt
python "$src/figures.py"

python "$src/channels.py" "$model" stage3 | tee channels.log
python "$src/check_channels.py" stage3 --model-dir "$model" | tee channel_checks.txt
python "$src/paired.py" > paired.txt
python "$src/shuffle.py" "$model" stage4 | tee shuffle.log
python "$src/shuffle_summary.py" > shuffle_summary.txt
python "$src/prefix_check.py" "$model" > prefix_check.txt
python "$src/assignment.py" "$model" stage5 | tee assignment.log
python "$src/assignment_summary.py" > assignment_summary.txt
python "$src/trajectory.py" > trajectory.txt
python "$src/channel_plot.py"
printf 'Reproduction complete in %s\n' "$PWD"
