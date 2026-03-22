#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Calibrate TeaCache polynomial coefficients for HunyuanImage3.

HunyuanImage3 uses a GPT-based architecture with KV cache, which is
incompatible with the standard hook-based coefficient estimator (PR #940).
This script collects (input_diff, output_diff) pairs directly from the
denoising loop and fits a polynomial, following the same math as
TeaCacheCoefficientEstimator.estimate().

Usage:
    python scripts/calibrate_hunyuan_teacache.py \
        --model /data/HunyuanImage-3.0 \
        --stage-configs-path vllm_omni/model_executor/stage_configs/hunyuan_image3_moe_dit.yaml \
        --num-prompts 10 \
        --poly-order 4

Output:
    Polynomial coefficients ready to paste into config.py:
    "HunyuanImage3Pipeline": [a4, a3, a2, a1, a0]
"""

import argparse
import json
import os

import numpy as np

# Calibration prompts (diverse scenes for robust estimation)
CALIBRATION_PROMPTS = [
    "A brown and white dog is running on the grass",
    "A beautiful sunset over the ocean with orange and purple clouds",
    "A cat sitting on a windowsill looking outside at the rain",
    "A futuristic city skyline at night with neon lights",
    "A bowl of fresh fruit on a wooden table in natural light",
    "A snowy mountain landscape with pine trees",
    "A red sports car driving on a winding mountain road",
    "An astronaut floating in space with Earth in the background",
    "A cozy coffee shop interior with warm lighting and books",
    "A field of sunflowers under a bright blue sky",
    "A medieval castle on top of a hill surrounded by fog",
    "A tropical beach with crystal clear water and palm trees",
    "A portrait of an elderly man with deep wrinkles and kind eyes",
    "A Japanese garden with a koi pond and cherry blossoms",
    "A bustling street market in Southeast Asia with colorful stalls",
    "A robot reading a book in a library",
    "A watercolor painting of a countryside cottage",
    "A close-up of raindrops on a spider web",
    "A majestic eagle soaring above the mountains",
    "A neon-lit cyberpunk alleyway with rain reflections",
]

_EPSILON = 1e-6


def calculate_relative_l1(current: np.ndarray, next_val: np.ndarray) -> float:
    """Calculate relative L1 distance (Eq. 4 from TeaCache paper).

    Same as coefficient_estimator.calculate_relative_l1().
    """
    diff = np.abs(current - next_val).sum()
    norm = np.abs(current).sum() + _EPSILON
    return diff / norm


def parse_args():
    parser = argparse.ArgumentParser(description="Calibrate TeaCache polynomial coefficients for HunyuanImage3")
    parser.add_argument("--model", type=str, required=True, help="Path to HunyuanImage3 model")
    parser.add_argument(
        "--stage-configs-path",
        type=str,
        default=None,
        help="Path to YAML stage config file",
    )
    parser.add_argument(
        "--num-prompts", type=int, default=10, help="Number of prompts for calibration (more = more accurate)"
    )
    parser.add_argument("--num-inference-steps", type=int, default=50, help="Number of inference steps per prompt")
    parser.add_argument("--poly-order", type=int, default=4, help="Polynomial order for fitting (default: 4)")
    parser.add_argument("--output", type=str, default=None, help="Output JSON file for coefficients (optional)")
    parser.add_argument("--height", type=int, default=1024, help="Image height")
    parser.add_argument("--width", type=int, default=1024, help="Image width")
    return parser.parse_args()


def main():
    args = parse_args()

    import torch

    from vllm_omni import Omni
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    from vllm_omni.platforms import current_omni_platform

    prompts = CALIBRATION_PROMPTS[: args.num_prompts]

    print("=" * 60)
    print("TeaCache Coefficient Calibration for HunyuanImage3")
    print("=" * 60)
    print(f"  Model: {args.model}")
    print(f"  Prompts: {len(prompts)}")
    print(f"  Inference steps: {args.num_inference_steps}")
    print(f"  Polynomial order: {args.poly_order}")
    print(f"  Image size: {args.width}x{args.height}")
    print()

    # ---- Patch the denoising loop to collect calibration data ----
    # We replace the tea cache decision logic with a data collector
    # that always computes and records (emb_rel_l1, output_rel_l1).
    # The denoising loop checks TEACACHE_CALIBRATION_FILE env var.
    calibration_data_file = "/tmp/hunyuan_teacache_calibration.jsonl"

    # Remove old data files (including per-rank files from previous runs)
    import glob

    for f in glob.glob(calibration_data_file + "*"):
        os.remove(f)

    # Set env var so denoising loop enters calibration path
    os.environ["TEACACHE_CALIBRATION_FILE"] = calibration_data_file

    # Build Omni kwargs
    omni_kwargs = {"model": args.model}
    if args.stage_configs_path:
        omni_kwargs["stage_configs_path"] = args.stage_configs_path

    # Patch: skip HF download for local model paths
    import vllm_omni.entrypoints.omni_base as _omni_base

    _original_download = _omni_base.omni_snapshot_download
    _omni_base.omni_snapshot_download = lambda model_id: model_id

    omni = Omni(**omni_kwargs)

    _omni_base.omni_snapshot_download = _original_download

    print("Running calibration (all steps computed, no caching)...")
    print("-" * 60)

    for idx, prompt in enumerate(prompts):
        print(f"\n[{idx + 1}/{len(prompts)}] {prompt[:60]}...")

        omni.generate(
            prompt,
            OmniDiffusionSamplingParams(
                height=args.height,
                width=args.width,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=0.0,
                generator=torch.Generator(current_omni_platform.device_type).manual_seed(42 + idx),
                num_outputs_per_prompt=1,
            ),
        )
        print("  Done.")

    omni.close()

    # Clean up env var
    del os.environ["TEACACHE_CALIBRATION_FILE"]

    # ---- Read collected data and fit polynomial ----
    print("\n" + "=" * 60)
    print("Fitting polynomial coefficients...")
    print("=" * 60)

    # Aggregate per-rank files (each TP worker writes to <base>.<rank>)
    emb_diffs = []
    output_diffs = []
    rank_files = sorted(glob.glob(calibration_data_file + ".*"))
    if not rank_files:
        print("\nERROR: No calibration data collected!")
        print("Make sure TEACACHE_CALIBRATION_FILE env var is set")
        print("and the denoising loop has calibration support.")
        return

    for rank_file in rank_files:
        with open(rank_file) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                emb_diffs.append(record["emb_rel_l1"])
                output_diffs.append(record["output_rel_l1"])

    # Deduplicate: TP workers produce identical data, keep only unique pairs
    # Round to 6 decimals to handle floating point noise across ranks
    seen = set()
    unique_emb = []
    unique_out = []
    for e, o in zip(emb_diffs, output_diffs):
        key = (round(e, 6), round(o, 6))
        if key not in seen:
            seen.add(key)
            unique_emb.append(e)
            unique_out.append(o)
    emb_diffs = unique_emb
    output_diffs = unique_out

    x = np.array(emb_diffs, dtype=np.float64)
    y = np.array(output_diffs, dtype=np.float64)

    print("\nData statistics:")
    print(f"  Count: {len(x)}")
    print(f"  Input Diffs (x):  min={x.min():.4e}, max={x.max():.4e}, mean={x.mean():.4e}")
    print(f"  Output Diffs (y): min={y.min():.4e}, max={y.max():.4e}, mean={y.mean():.4e}")

    coefficients = np.polyfit(x, y, args.poly_order).tolist()

    print(f"\nEstimated coefficients (poly_order={args.poly_order}):")
    print(f"  {coefficients}")

    print("\nPaste into config.py:")
    print('    "HunyuanImage3Pipeline": [')
    for i, c in enumerate(coefficients):
        comma = "," if i < len(coefficients) - 1 else ","
        print(f"        {c:.8e}{comma}")
    print("    ],")

    if args.output:
        result = {
            "model": args.model,
            "num_prompts": len(prompts),
            "num_inference_steps": args.num_inference_steps,
            "poly_order": args.poly_order,
            "data_count": len(x),
            "coefficients": coefficients,
            "input_diffs_stats": {
                "min": float(x.min()),
                "max": float(x.max()),
                "mean": float(x.mean()),
            },
            "output_diffs_stats": {
                "min": float(y.min()),
                "max": float(y.max()),
                "mean": float(y.mean()),
            },
        }
        with open(args.output, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
