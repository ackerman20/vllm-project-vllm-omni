# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import os
import sys

AUDIOX_SRC_ENV = "AUDIOX_SRC"


def audiox_src_root() -> str:
    root = os.environ.get(AUDIOX_SRC_ENV, "").strip()
    if not root:
        raise RuntimeError(
            f"Set {AUDIOX_SRC_ENV} to the root of a clone of "
            "https://github.com/ZeyueT/AudioX (directory that contains the `audiox` package)."
        )
    return os.path.abspath(root)


def insert_audiox_repo_path() -> None:
    root = os.environ.get(AUDIOX_SRC_ENV, "").strip()
    if root and root not in sys.path:
        sys.path.insert(0, os.path.abspath(root))
