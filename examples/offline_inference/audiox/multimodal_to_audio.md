# AudioX offline multimodal-to-audio

This example runs [AudioX](https://github.com/ZeyueT/AudioX) through vLLM-Omni’s diffusion stage, same idea as DreamID-Omni’s download + offline script pattern.

## Prerequisites

1. **vLLM-Omni** installed from this repo (with diffusion + AudioX pipeline).
2. **Upstream AudioX** clone with the `audiox` Python package — by convention **`~/AudioX`**:

   ```bash
   git clone https://github.com/ZeyueT/AudioX ~/AudioX
   cd ~/AudioX && pip install -e .
   ```

   Install any extra deps AudioX lists (e.g. `decord`, `torchaudio`) for video/audio I/O.

3. **Environment**: point **`AUDIOX_SRC`** at that clone root (the directory that contains the `audiox` folder). If you use `~/AudioX`, either:

   ```bash
   export AUDIOX_SRC=~/AudioX
   ```

   or pass `--audiox-src ~/AudioX` to `multimodal_to_audio.py`.

## Download weights

From `examples/offline_inference/audiox/`:

```bash
# Required: pass --model (or --repo-id for a custom HF id)
python download_audiox.py --model maf-mmdit --output-dir ./audiox_weights
python download_audiox.py --model maf --output-dir ./audiox_weights_maf
python download_audiox.py --model base --output-dir ./audiox_weights_base
```

Optional: fetch VAE / synchformer with `--full`. Use `--repo-id ORG/NAME` instead of `--model` for a custom mirror.

## Directory layout

```text
audiox_weights/
  model_index.json          # _class_name: AudioXPipeline
  transformer/config.json   # {}
  config.json
  model.ckpt
  # optional: VAE.ckpt, synchformer_state_dict.pth, ...
```

## Run (six tasks)

Assume `export AUDIOX_SRC=~/AudioX` and weights in `./audiox_weights`.

### Sample video assets (for v2a, v2m, tv2a, tv2m)

If you do not have a video clip:

```bash
python download_audiox_assets.py --output-dir ./assets
export AUDIOX_VIDEO=./assets/sample_clip.mp4
```

Or run `./run_six_tasks.sh` after setting `AUDIOX_VIDEO` (and `AUDIOX_MODEL`, `AUDIOX_SRC`).

### Sample prompts (from AudioX project page)

| Task | Prompt |
|------|--------|
| **T2A** | Rain falling on a rooftop with distant thunder |
| **T2M** | Smooth urban R&B beat with a mellow groove |
| **V2A** | (empty — video only) |
| **V2M** | (empty — video only) |
| **TV2A** | Emphasize ambient sounds and subtle background texture matching the visuals |
| **TV2M** | Light melodic background music matching the clip's mood |

**T2A — text → audio**

```bash
python multimodal_to_audio.py --model ./audiox_weights --task t2a \
  --prompt "Rain falling on a rooftop with distant thunder"
```

**T2M — text → music**

```bash
python multimodal_to_audio.py --model ./audiox_weights --task t2m \
  --prompt "Smooth urban R&B beat with a mellow groove"
```

**V2A — video → audio**

```bash
python multimodal_to_audio.py --model ./audiox_weights --task v2a \
  --video-path /path/to/video.mp4 --prompt ""
```

**V2M — video → music**

```bash
python multimodal_to_audio.py --model ./audiox_weights --task v2m \
  --video-path /path/to/video.mp4 --prompt ""
```

**TV2A — text + video → audio**

```bash
python multimodal_to_audio.py --model ./audiox_weights --task tv2a \
  --prompt "Emphasize ambient sounds and subtle background texture matching the visuals" \
  --video-path /path/to/video.mp4
```

**TV2M — text + video → music**

```bash
python multimodal_to_audio.py --model ./audiox_weights --task tv2m \
  --prompt "Light melodic background music matching the clip's mood" \
  --video-path /path/to/video.mp4
```

**Optional reference audio** (timbre / control, if used by your checkpoint):

```bash
python multimodal_to_audio.py --model ./audiox_weights --task t2a \
  --prompt "Similar energy but different melody." \
  --reference-audio-path /path/to/ref.wav
```

Useful flags: `--seconds-total`, `--seconds-start`, `--num-inference-steps`, `--guidance-scale`, `--negative-prompt`, `--output`, `--sample-rate` (default `48000` for saving; align with `config.json` if you change the model).

## VRAM and performance

- AudioX is a **single-stage diffusion** model; VRAM depends on sequence length, video conditioning, and batch size. **Start with a short `--seconds-total`** and a **short clip** / low resolution for video tasks.
- If you hit OOM, try shorter audio duration, fewer denoising steps, smaller video temporal extent, or pass **`--enable-cpu-offload`** to `multimodal_to_audio.py` (lower VRAM, slower).
- **CPU offload** and **TP/SP** parity for AudioX should be treated as **best-effort** until validated on your GPU; see the repo’s diffusion acceleration docs when they list AudioX.

## Troubleshooting

- **`Failed to import AudioX Python package`**: fix `AUDIOX_SRC` / `--audiox-src` and run `pip install -e .` in the AudioX repo.
- **Missing `transformer/config.json`**: re-run `download_audiox.py --model …` (or `--repo-id …`) or create `transformer/config.json` containing `{}`.
- **Task / input errors**: `tv2a` / `tv2m` require a **non-empty** `--prompt`; `v2a` / `v2m` / `tv2a` / `tv2m` require **`--video-path`**.
