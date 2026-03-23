# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Download AudioX weights from Hugging Face and lay them out for vLLM-Omni.

You must pass **either** ``--model`` (``base`` | ``maf`` | ``maf-mmdit``) **or**
``--repo-id`` (full Hugging Face model id). Creates ``model_index.json`` and
``transformer/config.json`` so the diffusion loader resolves ``AudioXPipeline``.

Example::

    python download_audiox.py --model maf-mmdit --output-dir ./audiox_weights
    python download_audiox.py --model maf --output-dir ./audiox_weights_maf
    python download_audiox.py --model base --output-dir ./audiox_weights_base

    # Or any Hugging Face repo id:
    python download_audiox.py --repo-id HKUSTAudio/AudioX-MAF-MMDiT --output-dir ./audiox_weights
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from huggingface_hub import snapshot_download

# Three model variants on Hugging Face:
# - base: general audio and music generation
# - maf: Multi-modal Adaptive Fusion (MAF) module
# - maf-mmdit: MAF + MMDiT (best quality)
REPO_BY_MODEL = {
    "base": "HKUSTAudio/AudioX",
    "maf": "HKUSTAudio/AudioX-MAF",
    "maf-mmdit": "HKUSTAudio/AudioX-MAF-MMDiT",
}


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
    parser = argparse.ArgumentParser(
        description="Download AudioX weights for vLLM-Omni. Requires --model or --repo-id."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./audiox_weights",
        help="Directory to store weights and bundle metadata (default: ./audiox_weights).",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--model",
        type=str,
        choices=list(REPO_BY_MODEL),
        metavar="NAME",
        help="AudioX variant: base, maf (~5.5 GB), or maf-mmdit (~11 GB). Maps to HKUSTAudio repos.",
    )
    source.add_argument(
        "--repo-id",
        type=str,
        metavar="ORG/NAME",
        help="Full Hugging Face model id (use instead of --model for custom mirrors).",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Also fetch VAE and synchformer checkpoints when present (larger download).",
    )
    args = parser.parse_args()

    repo_id = args.repo_id if args.repo_id is not None else REPO_BY_MODEL[args.model]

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
