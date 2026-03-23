#!/usr/bin/env bash
# Run all six AudioX tasks once (offline). Requires a local weight dir from download_audiox.py
# and a short video file for v2*/tv* tasks.
#
# Usage:
#   export AUDIOX_SRC=~/AudioX
#   export AUDIOX_MODEL=/path/to/audiox_weights   # or use AUDIOX_MODEL_VARIANT
#   export AUDIOX_VIDEO=/path/to/clip.mp4
#   ./run_six_tasks.sh
#
# Model variants (set AUDIOX_MODEL_VARIANT if AUDIOX_MODEL is unset):
#   base       - HKUSTAudio/AudioX (general audio/music)
#   maf        - HKUSTAudio/AudioX-MAF (~5.5 GB)
#   maf-mmdit  - HKUSTAudio/AudioX-MAF-MMDiT (~11 GB, default)
#
# Download weights (required: --model or --repo-id):
#   python download_audiox.py --model maf-mmdit --output-dir ./audiox_weights
#   python download_audiox.py --model maf --output-dir ./audiox_weights_maf
#
# Sample videos:
#   python download_audiox_assets.py --output-dir ./assets
#   export AUDIOX_VIDEO=./assets/sample_animal.mp4

set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
VARIANT="${AUDIOX_MODEL_VARIANT:-maf-mmdit}"
case "$VARIANT" in
  maf-mmdit) DEFAULT_MODEL="$ROOT/audiox_weights" ;;
  *)         DEFAULT_MODEL="$ROOT/audiox_weights_${VARIANT}" ;;
esac
MODEL="${AUDIOX_MODEL:-$DEFAULT_MODEL}"
VIDEO="${AUDIOX_VIDEO:-}"
SRC="${AUDIOX_SRC:-$HOME/AudioX}"

if [[ -z "$MODEL" || ! -d "$MODEL" ]]; then
  echo "Set AUDIOX_MODEL to your weight directory (from download_audiox.py)." >&2
  exit 1
fi
if [[ -z "$VIDEO" || ! -f "$VIDEO" ]]; then
  echo "Set AUDIOX_VIDEO to a short video file for v2*/tv* tasks." >&2
  exit 1
fi
if [[ ! -d "$SRC" ]]; then
  echo "AudioX clone not found at $SRC — set AUDIOX_SRC." >&2
  exit 1
fi

export AUDIOX_SRC="$SRC"
OUT="${AUDIOX_OUT_DIR:-$ROOT/audiox_task_outputs}"
mkdir -p "$OUT"

run() {
  local task="$1"
  shift
  echo "=== $task ==="
  python "$ROOT/multimodal_to_audio.py" --model "$MODEL" --task "$task" "$@" \
    --output "$OUT/${task}.wav" --num-inference-steps "${AUDIOX_STEPS:-50}" \
    --seconds-total "${AUDIOX_SECONDS:-2.0}"
}

# Prompts from audiox_sample_prompts.py (AudioX project page / paper)
run t2a --prompt "Rain falling on a rooftop with distant thunder"
run t2m --prompt "Smooth urban R&B beat with a mellow groove"
run v2a --video-path "$VIDEO" --prompt ""
run v2m --video-path "$VIDEO" --prompt ""
run tv2a --prompt "Emphasize ambient sounds and subtle background texture matching the visuals" --video-path "$VIDEO"
run tv2m --prompt "Light melodic background music matching the clip's mood" --video-path "$VIDEO"

echo "Wrote WAVs under $OUT"
