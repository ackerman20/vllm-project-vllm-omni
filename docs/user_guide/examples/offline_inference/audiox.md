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

1. **vLLM-Omni** with diffusion enabled (and **vLLM** installed separately as usual).
2. **AudioX-related PyPI packages** (not part of core vLLM-Omni requirements):

    ```bash
    pip install -e ".[audiox]"
    pip install -r requirements/audiox-protobuf.txt
    ```

    The second line restores a **vLLM-compatible protobuf** after **descript-audio-codec** installs (see `requirements/audiox.txt` in the repo).

3. Inference code lives under **`vllm_omni.diffusion.models.audiox`** — no separate **`AudioX` git clone** or **`AUDIOX_SRC`** is required for `end2end.py`.
4. **`end2end.py`** defaults **`DIFFUSION_ATTENTION_BACKEND=TORCH_SDPA`** when unset, so the example runs on setups where **Flash / fa3-fwd** fails (e.g. FP16 on some GPUs). Override with **`export DIFFUSION_ATTENTION_BACKEND=FLASH_ATTN`** if your Flash stack works.
5. Install **`ffmpeg`** for video-conditioned tasks and for Pexels sample download in `run --config` mode.

## Config-driven run

From `examples/offline_inference/audiox/`:

`run_audiox_sample_task.sh` sets `PYTHONPATH` to the vLLM-Omni repo root and runs `end2end.py run` with `configs/<AUDIOX_CLIP>.json` (default clip: `animal`). If you invoke `python end2end.py` directly, point `PYTHONPATH` at the repo root when you do not have an editable install.

```bash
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

- **Import errors** (`k_diffusion`, `dac`, `einops_exts`, …): install **`.[audiox]`** and **`requirements/audiox-protobuf.txt`** (see Prerequisites).
- **vLLM / protobuf errors** after AudioX deps: run **`pip install -r requirements/audiox-protobuf.txt`** again.
- **Dummy run / Flash / FP16 errors**: rely on the default **`TORCH_SDPA`** in `end2end.py`, or fix your Flash / **fa3-fwd** build for your GPU.
- **Missing `transformer/config.json`**: re-run `end2end.py run --config …` with downloads enabled, or add `transformer/config.json` containing `{}`.
- **`tv2a` / `tv2m`**: require a **non-empty** `--prompt`. **`v2a` / `v2m` / `tv2a` / `tv2m`**: require **`--video-path`** (or a config that supplies a video file).

## Example script

??? abstract "end2end.py"
    ``````py
    --8<-- "examples/offline_inference/audiox/end2end.py"
    ``````
