# Multimodal-To-Audio (AudioX)

Source: <https://github.com/vllm-project/vllm-omni/tree/main/examples/offline_inference/audiox>.

[AudioX](https://github.com/ZeyueT/AudioX) generates audio from **text**, **video**, or **text + video**, with optional **reference audio**, using the `AudioXPipeline` diffusion integration in vLLM-Omni. Three model variants are supported:

| Model | HF Repo | Description |
|-------|---------|-------------|
| **AudioX** | `HKUSTAudio/AudioX` | Base model for general audio and music generation |
| **AudioX-MAF** | `HKUSTAudio/AudioX-MAF` | Model with Multi-modal Adaptive Fusion (MAF) module (~5.5 GB) |
| **AudioX-MAF-MMDiT** | `HKUSTAudio/AudioX-MAF-MMDiT` | MAF + MMDiT, best quality (~11 GB) |

The flow matches other offline bundles: download weights, add `model_index.json`, then run a small `Omni()` driver script.

## Prerequisites

1. **vLLM-Omni** with diffusion enabled.
2. **Upstream AudioX** as an editable install (the repo must expose the `audiox` package). A typical layout is **`~/AudioX`**:

    ```bash
    git clone https://github.com/ZeyueT/AudioX ~/AudioX
    cd ~/AudioX && pip install -e .
    ```

    Install extras AudioX needs for decoding (for example `decord`, `torchaudio`) when you use video-conditioned tasks.

3. **`AUDIOX_SRC`**: set this to the **root of that clone** (the directory that contains the `audiox/` folder), or pass `--audiox-src` to the example script:

    ```bash
    export AUDIOX_SRC=~/AudioX
    ```

## Download weights and layout

From `examples/offline_inference/audiox/`:

```bash
# Required: --model (or --repo-id for a custom Hugging Face id)
python download_audiox.py --model maf-mmdit --output-dir ./audiox_weights
python download_audiox.py --model maf --output-dir ./audiox_weights_maf
python download_audiox.py --model base --output-dir ./audiox_weights_base
```

Optional: also fetch `VAE.ckpt` and `synchformer_state_dict.pth` when present:

```bash
python download_audiox.py --model maf-mmdit --output-dir ./audiox_weights --full
```

The helper writes **`model_index.json`** (`"_class_name": "AudioXPipeline"`) plus **`transformer/config.json`** so the diffusion loader can resolve the bundle.

Expected layout:

```text
audiox_weights/
  model_index.json
  transformer/config.json
  config.json
  model.ckpt
```

## Tasks and CLI

Tasks are selected with **`--task`**: `t2a`, `t2m`, `v2a`, `v2m`, `tv2a`, `tv2m` (text-only, video-only, or text+video; “a” vs “m” is prompt style / music-oriented usage).

Assume `export AUDIOX_SRC=~/AudioX` and weights under `./audiox_weights`.

**Text → audio**

```bash
python multimodal_to_audio.py --model ./audiox_weights --task t2a \
  --prompt "A busy city street with horns and footsteps."
```

**Text → music**

```bash
python multimodal_to_audio.py --model ./audiox_weights --task t2m \
  --prompt "Uplifting electronic dance music with a steady beat."
```

**Video → audio / music**

```bash
python multimodal_to_audio.py --model ./audiox_weights --task v2a \
  --video-path /path/to/video.mp4 --prompt ""
```

**Text + video → audio / music**

```bash
python multimodal_to_audio.py --model ./audiox_weights --task tv2a \
  --prompt "Emphasize subtle wind and distant traffic." \
  --video-path /path/to/video.mp4
```

**Optional reference audio**

```bash
python multimodal_to_audio.py --model ./audiox_weights --task t2a \
  --prompt "Similar energy but different melody." \
  --reference-audio-path /path/to/ref.wav
```

Other useful flags: `--seconds-total`, `--seconds-start`, `--num-inference-steps`, `--guidance-scale`, `--negative-prompt`, `--output`, `--sample-rate`, `--enable-cpu-offload`.

## VRAM and performance

VRAM depends on audio length, video conditioning, and step count. Prefer **short** `--seconds-total` and **short** clips for video tasks while testing. Use **`--enable-cpu-offload`** if you need to trade speed for memory.

## Troubleshooting

- **Import errors for `audiox`**: fix `AUDIOX_SRC` / `--audiox-src` and reinstall the upstream repo with `pip install -e .`.
- **Missing `transformer/config.json`**: re-run `download_audiox.py --model …` (or `--repo-id …`) or add `transformer/config.json` containing `{}`.
- **`tv2a` / `tv2m`**: require a **non-empty** `--prompt`. **`v2a` / `v2m` / `tv2a` / `tv2m`**: require **`--video-path`**.

## Example scripts

??? abstract "download_audiox.py"
    ``````py
    --8<-- "examples/offline_inference/audiox/download_audiox.py"
    ``````

??? abstract "multimodal_to_audio.py"
    ``````py
    --8<-- "examples/offline_inference/audiox/multimodal_to_audio.py"
    ``````
