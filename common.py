"""Shared paths and constants for the LIBERO video-action study."""

import os
from pathlib import Path

DATA = Path(os.environ.get("VIDACT_DATA", Path.home() / "vidact_data"))
RUNS = Path(os.environ.get("VIDACT_RUNS", Path.home() / "vidact_runs"))

# LIBERO-Goal: one kitchen scene, ten goals. These are the target tasks; each gets only a few
# labelled demos. Task indices are those of HuggingFaceVLA/libero (= lerobot/libero).
GOAL_TASK_INDEX = list(range(10, 20))

# Action-free video pool: LIBERO-90 (other scenes and tasks). "turn on the stove" also appears in
# LIBERO-Goal word for word, so it is left out of the pool.
POOL_EXCLUDE = {"turn on the stove"}

CTX = 9          # context frames given to the video model (now and the 8 before it)
HORIZON = 16     # frames predicted, and actions per chunk
FUTURE_AT = (4, 8, 12, 16)   # predicted frames the IDM reads (steps after now)
IMG = 256        # dataset / sim camera resolution
VID_RES = 512    # resolution the video model works at (LIBERO frames upsampled)
IDM_RES = 128    # resolution the IDM reads
