# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Download AudioX weights from Hugging Face and lay them out for vLLM-Omni.

Creates ``model_index.json`` (``_class_name``: ``AudioXPipeline``) and an empty
``transformer/config.json`` so :class:`~vllm_omni.entrypoints.async_omni_diffusion.AsyncOmniDiffusion`
can resolve the pipeline the same way as other diffusers-style bundles.

Example::

    python download_audiox.py --output-dir ./audiox_weights
    # Smaller checkpoint (~5.5 GB instead of ~11 GB for model.ckpt):
    python download_audiox.py --output-dir ./audiox_weights --small
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from huggingface_hub import snapshot_download

# Full MAF+MMDiT checkpoint (~11 GB model.ckpt on HF).
DEFAULT_REPO = "HKUSTAudio/AudioX-MAF-MMDiT"
# Smaller MAF-only checkpoint (~5.5 GB model.ckpt). Same `config.json` shape; use when disk is tight.
SMALL_REPO = "HKUSTAudio/AudioX-MAF"


def timed_download(repo_id: str, local_dir: str, *, allow_patterns: list[str] | None) -> None:
    if os.path.isdir(local_dir) and any(Path(local_dir).iterdir()):
        print(f"Directory {local_dir} is non-empty. Re-downloading into it (HF may skip existing files).")
    print(f"Downloading {repo_id} -> {local_dir}")
    t0 = time.perf_counter()
    snapshot_download(
        repo_id=repo_id,
        local_dir=local_dir,
        local_dir_use_symlinks=False,
        allow_patterns=allow_patterns,
    )
    print(f"Finished in {time.perf_counter() - t0:.1f}s")


def write_bundle_metadata(output_dir: str) -> None:
    root = Path(output_dir)
    index_path = root / "model_index.json"
    data = {
        "_class_name": "AudioXPipeline",
        "config": "config.json",
        "checkpoint": "model.ckpt",
    }
    index_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {index_path}")

    tf_dir = root / "transformer"
    tf_dir.mkdir(parents=True, exist_ok=True)
    tf_cfg = tf_dir / "config.json"
    tf_cfg.write_text("{}\n", encoding="utf-8")
    print(f"Wrote {tf_cfg}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download AudioX MAF+MMDiT weights for vLLM-Omni.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./audiox_weights",
        help="Directory to store weights and bundle metadata (default: ./audiox_weights).",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default=None,
        help=f"Hugging Face model repo (default: {DEFAULT_REPO}, or {SMALL_REPO} if --small).",
    )
    parser.add_argument(
        "--small",
        action="store_true",
        help=f"Download {SMALL_REPO} (~5.5 GB ckpt) instead of {DEFAULT_REPO} (~11 GB ckpt).",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Also fetch VAE and synchformer checkpoints when present (larger download).",
    )
    args = parser.parse_args()

    repo_id = args.repo_id
    if repo_id is None:
        repo_id = SMALL_REPO if args.small else DEFAULT_REPO

    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    allow_patterns = ["config.json", "model.ckpt", "README.md", ".gitattributes"]
    if args.full:
        allow_patterns.extend(["VAE.ckpt", "synchformer_state_dict.pth"])

    timed_download(repo_id, output_dir, allow_patterns=allow_patterns)
    write_bundle_metadata(output_dir)
    print("\nNext: clone AudioX to ~/AudioX (or any path), then `pip install -e .` in that repo.")
    print("Export AUDIOX_SRC to that directory before running multimodal_to_audio.py.")


if __name__ == "__main__":
    main()
