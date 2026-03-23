# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Sample prompts for the six AudioX tasks. Curated from the AudioX project page and paper.

Use with multimodal_to_audio.py or run_six_tasks.sh. Prompts are chosen for variety
and to match typical AudioX demo quality.
"""

# fmt: off
SAMPLE_PROMPTS = {
    # Text-to-Audio: general sound effects / ambient
    "t2a": "Rain falling on a rooftop with distant thunder",

    # Text-to-Music: musical style / mood
    "t2m": "Smooth urban R&B beat with a mellow groove",

    # Video-to-Audio: no prompt (video-only; use empty string)
    "v2a": "",

    # Video-to-Music: no prompt (video-only)
    "v2m": "",

    # Text+Video-to-Audio: text guides the sound style for the video
    "tv2a": "Emphasize ambient sounds and subtle background texture matching the visuals",

    # Text+Video-to-Music: text guides the music style for the video
    "tv2m": "Light melodic background music matching the clip's mood",
}
# fmt: on

# Alternative prompts for variety (optional overrides)
ALTERNATIVES = {
    "t2a": [
        "A person is snoring",
        "Ocean waves crashing",
        "A toilet flushing",
        "Typing on a keyboard",
    ],
    "t2m": [
        "A suspenseful scene in a haunted mansion",
        "Uplifting ukulele tune for a travel vlog",
        "An orchestral music piece for a fantasy world",
        "Produce upbeat electronic music for a dance party",
    ],
    "tv2a": [
        "Car driving on a gravel road",
        "Waterfall in the jungle",
        "Helicopter landing",
    ],
    "tv2m": [
        "Calm nature scenes",
        "Sci-fi trailer",
    ],
}


def get_prompt(task: str, variant: int = 0) -> str:
    """Return prompt for a task. variant=0 uses main; variant>0 uses ALTERNATIVES."""
    task = task.lower()
    if task in ("v2a", "v2m"):
        return ""
    if variant == 0:
        return SAMPLE_PROMPTS.get(task, "")
    alts = ALTERNATIVES.get(task, [])
    idx = (variant - 1) % len(alts) if alts else 0
    return alts[idx] if alts else SAMPLE_PROMPTS.get(task, "")
