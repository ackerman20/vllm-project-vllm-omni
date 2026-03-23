# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Download and trim sample video assets for AudioX video-conditioned tasks (v2a, v2m, tv2a, tv2m).

Uses human/animal content from Google's gtv-videos-bucket (Blender Foundation, CC-licensed).
Downloads full clips, trims to 5 seconds (AudioX CLIP conditioning uses 10 s internally;
shorter input is fine and reduces VRAM). Requires ffmpeg.

Example::

    python download_audiox_assets.py --output-dir ./assets
    export AUDIOX_VIDEO=./assets/sample_animal.mp4
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

# Google gtv-videos-bucket (Blender Foundation, CC BY). Public test assets.
BIG_BUCK_BUNNY_URL = "https://commondatastorage.googleapis.com/gtv-videos-bucket/sample/BigBuckBunny.mp4"
ELEPHANTS_DREAM_URL = "https://commondatastorage.googleapis.com/gtv-videos-bucket/sample/ElephantsDream.mp4"

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "assets"
TRIM_SECONDS = 5


def download_and_trim(url: str, dest: Path, seconds: int) -> None:
    """Stream URL, trim to first `seconds`, write to dest. Skips full download."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Streaming and trimming {url} -> {dest} ({seconds} s)")
    subprocess.run(
        ["ffmpeg", "-y", "-i", url, "-t", str(seconds), "-c", "copy", str(dest)],
        check=True,
        capture_output=True,
    )
    size_mb = dest.stat().st_size / (1024 * 1024)
    print(f"Saved {dest} ({size_mb:.2f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and trim sample videos (human/animal) for AudioX v2a/v2m/tv2a/tv2m."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory to store videos (default: examples/.../audiox/assets).",
    )
    parser.add_argument(
        "--seconds",
        type=int,
        default=TRIM_SECONDS,
        help=f"Trim each clip to this many seconds (default: {TRIM_SECONDS}).",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Animal: Big Buck Bunny (rabbit) – streams and trims without full download
    download_and_trim(BIG_BUCK_BUNNY_URL, out_dir / "sample_animal.mp4", args.seconds)

    # Human: Elephants Dream (humanoid characters)
    download_and_trim(ELEPHANTS_DREAM_URL, out_dir / "sample_human.mp4", args.seconds)

    print(f"\nSet AUDIOX_VIDEO to use a clip, e.g.:")
    print(f"  export AUDIOX_VIDEO={out_dir / 'sample_animal.mp4'}")
    print(f"  export AUDIOX_VIDEO={out_dir / 'sample_human.mp4'}")


if __name__ == "__main__":
    main()
