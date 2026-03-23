# AudioX offline inference (vLLM-Omni)

This folder runs [AudioX](https://github.com/ZeyueT/AudioX) through the `AudioXPipeline` integration: **Hugging Face weights**, optional **sample stock videos** (Pexels), and **`Omni()`** inference.

## Prerequisites

1. **vLLM-Omni** with diffusion support.
2. **Upstream AudioX** installed from a local clone (the `audiox` Python package is not on PyPI in the same form the pipeline expects):

   ```bash
   git clone https://github.com/ZeyueT/AudioX ~/AudioX
   cd ~/AudioX && pip install -e .
   ```

   Install whatever extras you need for video decoding (for example `decord`, `torchaudio`).

3. **`AUDIOX_SRC`**: root of that clone (directory that contains the `audiox/` package), e.g. `export AUDIOX_SRC=~/AudioX`.

## Quick start

From the vLLM-Omni repo root (or anywhere), with `PYTHONPATH` pointing at the repo if you are not using an editable install:

```bash
export AUDIOX_SRC=~/AudioX
cd examples/offline_inference/audiox

# One command: HF weights + assets (if missing) + all six tasks
./run_audiox_sample_task.sh
```

Equivalent without the shell helper:

```bash
export AUDIOX_SRC=~/AudioX
python end2end.py run --config configs/animal.json
```

## `end2end.py`

| Subcommand | Purpose |
|------------|---------|
| `run --config PATH` | Load JSON config; download weights/assets when configured and missing; run the task list. |
| `infer …` | Single-task inference (CLI flags for task, prompt, video, steps, etc.). |

Examples:

```bash
# Config-driven batch (animal clip bundle)
python end2end.py run --config configs/animal.json

# Human clip, custom HF bundle directory (skips download)
export AUDIOX_MODEL=/data/audiox_weights
python end2end.py run --config configs/human.json

# Subset of tasks
export AUDIOX_TASKS="t2a tv2a"
python end2end.py run --config configs/animal.json

# Single-shot debugging
python end2end.py infer --model ./audiox_weights --task t2a \
  --prompt "A busy city street with horns and footsteps."
```

Skip downloads (you already have weights and videos):

```bash
python end2end.py run --config configs/animal.json \
  --skip-download-weights --skip-download-assets
```

## JSON config

See `configs/animal.json` and `configs/human.json`. Main sections:

- **`weights`**: `hf_model` (`base` \| `maf` \| `maf-mmdit`), `local_dir`, `full` (VAE + synchformer), `download_if_missing`, optional `repo_id` (full Hugging Face id).
- **`assets`**: `local_dir`, `trim_seconds`, `download_if_missing`.
- **`run`**: `clip` (`animal` \| `human`), optional `tasks` list, `output_root`, `num_inference_steps`, `seconds_total`, etc.

Paths in the config are relative to this directory unless absolute.

## Environment variables

| Variable | Effect |
|----------|--------|
| `AUDIOX_SRC` | AudioX git clone root (required). |
| `AUDIOX_CONFIG` | Path to JSON config (shell default: `configs/<AUDIOX_CLIP>.json`). |
| `AUDIOX_CLIP` | `animal` or `human`; selects default config when `AUDIOX_CONFIG` is unset. |
| `AUDIOX_MODEL` | Weight directory; if set, HF download is skipped. |
| `AUDIOX_MODEL_VARIANT` | When `AUDIOX_MODEL` is unset, sets `hf_model` and default weight dir (`audiox_weights` or `audiox_weights_<variant>`). |
| `AUDIOX_VIDEO` | Override video path for `v2*` / `tv2*` tasks. |
| `AUDIOX_ASSETS_DIR` | Not read by `end2end.py`; use a custom config `assets.local_dir` or `AUDIOX_VIDEO`. |
| `AUDIOX_TASKS` | Comma/space-separated subset of `t2a t2m v2a v2m tv2a tv2m`. |
| `AUDIOX_TASKS_FILE` | Same tasks, one per line (`#` comments allowed). |
| `AUDIOX_STEPS` | `num_inference_steps` override. |
| `AUDIOX_SECONDS` | `seconds_total` override. |
| `AUDIOX_OUT_DIR` | Exact output directory (no `model_slug/clip` subdirs). |
| `AUDIOX_TASK_OUTPUT_ROOT` | Root under this folder for `audiox_task_outputs/<slug>/<clip>/`. |
| `AUDIOX_PR_MODEL_SLUG` | Folder name under the output root (default: `hf_model`). |

## Model variants (Hugging Face)

| Key | Repo |
|-----|------|
| `base` | `HKUSTAudio/AudioX` |
| `maf` | `HKUSTAudio/AudioX-MAF` |
| `maf-mmdit` | `HKUSTAudio/AudioX-MAF-MMDiT` |

## Outputs

Default layout:

```text
audiox_task_outputs/<model_slug>/<animal|human>/{t2a,t2m,v2a,v2m,tv2a,tv2m}.wav
```

## Troubleshooting

- **`audiox` import errors**: fix `AUDIOX_SRC` and reinstall the upstream repo with `pip install -e .`.
- **Missing `transformer/config.json`**: re-run `end2end.py run` with downloads enabled, or add `transformer/config.json` containing `{}` under the weight bundle.
- **`tv2a` / `tv2m`**: require a **non-empty** prompt (provided by the clip bundle in `run` mode). **`v2*` / `tv2*`**: require a video file (downloaded assets or `AUDIOX_VIDEO`).
- **VRAM**: shorten `seconds_total`, reduce steps, shorter video clips, or `enable_cpu_offload: true` in config / `--enable-cpu-offload` for `infer`.

## License

Sample videos are fetched from [Pexels](https://www.pexels.com/license/) download URLs; cache them under `assets/` for local use.
