#!/usr/bin/env bash
# Run all six AudioX tasks once (offline). Requires a local weight dir from download_audiox.py
# and a short video file for v2*/tv* tasks.
#
# Usage:
#   export AUDIOX_SRC=~/AudioX
#   export AUDIOX_MODEL=/path/to/audiox_weights
#   export AUDIOX_VIDEO=/path/to/clip.mp4   # few seconds, any common format
#   ./run_six_tasks.sh
#
# Smallest public weights (less disk than MMDiT):
#   python download_audiox.py --output-dir "$AUDIOX_MODEL" --small
# You still need roughly **6 GB free** for model.ckpt (MAF) or **12 GB** for MMDiT.

set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
MODEL="${AUDIOX_MODEL:-}"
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

run t2a --prompt "Short ambient cafe noise, a few seconds."
run t2m --prompt "Brief calm piano phrase."
run v2a --video-path "$VIDEO" --prompt ""
run v2m --video-path "$VIDEO" --prompt ""
run tv2a --prompt "Emphasize subtle background texture." --video-path "$VIDEO"
run tv2m --prompt "Light melodic background matching the clip." --video-path "$VIDEO"

echo "Wrote WAVs under $OUT"
