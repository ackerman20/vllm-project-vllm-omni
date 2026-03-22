# AudioX offline multimodal-to-audio

This example runs [AudioX](https://github.com/ZeyueT/AudioX) (MAF + MMDiT) through vLLM-Omni’s diffusion stage, same idea as DreamID-Omni’s download + offline script pattern.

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
python download_audiox.py --output-dir ./audiox_weights
```

Optional larger download (VAE / synchformer files when present):

```bash
python download_audiox.py --output-dir ./audiox_weights --full
```

This writes:

- `config.json`, `model.ckpt` (and optional checkpoints) from Hugging Face **`HKUSTAudio/AudioX-MAF-MMDiT`** (override with `--repo-id`).
- **`model_index.json`** with `"_class_name": "AudioXPipeline"` so Omni resolves the pipeline class.
- **`transformer/config.json`** as `{}` so the diffusion loader accepts the bundle (custom models without a diffusers transformer config).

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

**T2A — text → audio**

```bash
python multimodal_to_audio.py --model ./audiox_weights --task t2a \
  --prompt "A busy city street with horns and footsteps."
```

**T2M — text → music**

```bash
python multimodal_to_audio.py --model ./audiox_weights --task t2m \
  --prompt "Uplifting electronic dance music with a steady beat."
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
  --prompt "Emphasize subtle wind and distant traffic." \
  --video-path /path/to/video.mp4
```

**TV2M — text + video → music**

```bash
python multimodal_to_audio.py --model ./audiox_weights --task tv2m \
  --prompt "Cinematic orchestral score matching the action." \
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
- **Missing `transformer/config.json`**: re-run `download_audiox.py` or create `transformer/config.json` containing `{}`.
- **Task / input errors**: `tv2a` / `tv2m` require a **non-empty** `--prompt`; `v2a` / `v2m` / `tv2a` / `tv2m` require **`--video-path`**.
