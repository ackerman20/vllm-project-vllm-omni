# AudioX offline inference

Source: [examples/offline_inference/audiox](https://github.com/vllm-project/vllm-omni/tree/main/examples/offline_inference/audiox) — see **`README.md`** there for the full workflow (`end2end.py`, JSON configs, shell helper).

[AudioX](https://github.com/ZeyueT/AudioX) generates audio from **text**, **video**, or **text + video**, with optional **reference audio**, using the `AudioXPipeline` diffusion integration in vLLM-Omni. Three model variants are supported:

| Model | HF Repo | Description |
|-------|---------|-------------|
| **AudioX** | `HKUSTAudio/AudioX` | Base model for general audio and music generation |
| **AudioX-MAF** | `HKUSTAudio/AudioX-MAF` | Model with Multi-modal Adaptive Fusion (MAF) module (~5.5 GB) |
| **AudioX-MAF-MMDiT** | `HKUSTAudio/AudioX-MAF-MMDiT` | MAF + MMDiT, best quality (~11 GB) |

The example is driven by **`end2end.py`**: it can download weights from Hugging Face, fetch trimmed sample videos, and run a task list from a JSON config, or run a single task via the `infer` subcommand.

## Prerequisites

1. **vLLM-Omni** with diffusion enabled.
2. **Upstream AudioX** as an editable install (the repo must expose the `audiox` package). A typical layout is **`~/AudioX`**:

    ```bash
    git clone https://github.com/ZeyueT/AudioX ~/AudioX
    cd ~/AudioX && pip install -e .
    ```

    Install extras AudioX needs for decoding (for example `decord`, `torchaudio`) when you use video-conditioned tasks.

3. **`AUDIOX_SRC`**: set this to the **root of that clone** (the directory that contains the `audiox/` folder):

    ```bash
    export AUDIOX_SRC=~/AudioX
    ```

## Config-driven run

From `examples/offline_inference/audiox/`:

`run_audiox_sample_task.sh` sets `PYTHONPATH` to the vLLM-Omni repo root and runs `end2end.py run` with `configs/<AUDIOX_CLIP>.json` (default clip: `animal`). If you invoke `python end2end.py` directly, point `PYTHONPATH` at the repo root when you do not have an editable install.

```bash
export AUDIOX_SRC=~/AudioX
./run_audiox_sample_task.sh
# or
python end2end.py run --config configs/animal.json
python end2end.py run --config configs/human.json
```

JSON configs under `configs/` set weight bundle paths, asset download options, clip (`animal` / `human`), and inference defaults. Weights are downloaded from Hugging Face when `model.ckpt` is missing and `download_if_missing` is true.

## Tasks and `infer` CLI

Tasks are **`t2a`**, **`t2m`**, **`v2a`**, **`v2m`**, **`tv2a`**, **`tv2m`** (text-only, video-only, or text+video; “a” vs “m” is prompt style / music-oriented usage).

Assume `export AUDIOX_SRC=~/AudioX` and weights under `./audiox_weights`.

**Text → audio**

```bash
python end2end.py infer --model ./audiox_weights --task t2a \
  --prompt "A busy city street with horns and footsteps."
```

**Text → music**

```bash
python end2end.py infer --model ./audiox_weights --task t2m \
  --prompt "Uplifting electronic dance music with a steady beat."
```

**Video → audio / music**

```bash
python end2end.py infer --model ./audiox_weights --task v2a \
  --video-path /path/to/video.mp4 --prompt ""
```

**Text + video → audio / music**

```bash
python end2end.py infer --model ./audiox_weights --task tv2a \
  --prompt "Emphasize subtle wind and distant traffic." \
  --video-path /path/to/video.mp4
```

**Optional reference audio**

```bash
python end2end.py infer --model ./audiox_weights --task t2a \
  --prompt "Similar energy but different melody." \
  --reference-audio-path /path/to/ref.wav
```

Other useful flags: `--seconds-total`, `--seconds-start`, `--num-inference-steps`, `--guidance-scale`, `--negative-prompt`, `--output`, `--sample-rate`, `--enable-cpu-offload`.

## VRAM and performance

VRAM depends on audio length, video conditioning, and step count. Prefer **short** `--seconds-total` and **short** clips for video tasks while testing. Use **`--enable-cpu-offload`** if you need to trade speed for memory.

## Troubleshooting

- **Import errors for `audiox`**: fix `AUDIOX_SRC` and reinstall the upstream repo with `pip install -e .`.
- **Missing `transformer/config.json`**: re-run `end2end.py run --config …` with downloads enabled, or add `transformer/config.json` containing `{}`.
- **`tv2a` / `tv2m`**: require a **non-empty** `--prompt`. **`v2a` / `v2m` / `tv2a` / `tv2m`**: require **`--video-path`** (or a config that supplies a video file).

## Example script

??? abstract "end2end.py"
    ``````py
    --8<-- "examples/offline_inference/audiox/end2end.py"
    ``````
