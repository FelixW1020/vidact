"""Download LIBERO-Goal (targets) and LIBERO-90 (action-free pool) and write one .npz per episode.

    python prep_data.py goal     # HuggingFaceVLA/libero, task_index 10-19   -> DATA/goal/
    python prep_data.py pool     # jesbu1/libero_90_lerobot                  -> DATA/pool/

Each .npz: agent (T,256,256,3) uint8, wrist (T,128,128,3) uint8, state (T,8), action (T,7), task (str).
Both sets come from the same OpenVLA-processed LIBERO release (no-op steps removed, images in the
same orientation); check_orientation.py checks them against the simulator.
"""

import io
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download
from PIL import Image

from common import DATA, GOAL_TASK_INDEX, POOL_EXCLUDE

SETS = {
    "goal": dict(repo="HuggingFaceVLA/libero", agent="observation.images.image",
                 wrist="observation.images.image2", state="observation.state", action="action"),
    "pool": dict(repo="jesbu1/libero_90_lerobot", agent="image", wrist="wrist_image",
                 state="state", action="actions"),
}


def decode(cell, size=None):
    if isinstance(cell, dict):
        cell = cell["bytes"]
    im = Image.open(io.BytesIO(cell)).convert("RGB")
    if size and im.size != (size, size):
        im = im.resize((size, size), Image.BILINEAR)
    return np.asarray(im)


def tasks_of(name, root):
    if name == "goal":
        import pandas as pd
        t = pd.read_parquet(root / "meta" / "tasks.parquet")
        return {int(i): s for s, i in zip(t.index, t["task_index"])}
    out = {}
    for line in (root / "meta" / "tasks.jsonl").read_text().splitlines():
        d = json.loads(line)
        out[d["task_index"]] = d["task"]
    return out


def do_file(args):
    name, path, tasks = args
    c = SETS[name]
    out = DATA / name
    t = pq.read_table(path)
    task_idx = t.column("task_index").to_numpy()
    keep = np.isin(task_idx, GOAL_TASK_INDEX) if name == "goal" else \
        np.array([tasks[int(i)] not in POOL_EXCLUDE for i in task_idx])
    if not keep.any():
        return 0
    t = t.filter(keep)
    ep = t.column("episode_index").to_numpy()
    fi = t.column("frame_index").to_numpy()
    rows = defaultdict(list)
    for r, e in enumerate(ep):
        rows[int(e)].append(r)
    n = 0
    agent_col, wrist_col = t.column(c["agent"]), t.column(c["wrist"])
    state = np.stack(t.column(c["state"]).to_numpy(zero_copy_only=False)).astype(np.float32)
    action = np.stack(t.column(c["action"]).to_numpy(zero_copy_only=False)).astype(np.float32)
    ti = t.column("task_index").to_numpy()
    for e, rs in rows.items():
        rs = sorted(rs, key=lambda r: fi[r])
        np.savez(out / f"ep_{e:05d}.npz",
                 agent=np.stack([decode(agent_col[r].as_py()) for r in rs]),
                 wrist=np.stack([decode(wrist_col[r].as_py(), 128) for r in rs]),
                 state=state[rs], action=action[rs], task=tasks[int(ti[rs[0]])])
        n += 1
    return n


def main(name):
    c = SETS[name]
    from pathlib import Path
    root = Path(snapshot_download(c["repo"], repo_type="dataset", local_dir=DATA / "hf" / name,
                                  allow_patterns=["data/**", "meta/**"], max_workers=16))
    (DATA / name).mkdir(parents=True, exist_ok=True)
    tasks = tasks_of(name, root)
    files = sorted((root / "data").rglob("*.parquet"))
    with ProcessPoolExecutor(16) as ex:
        n = sum(ex.map(do_file, [(name, f, tasks) for f in files]))
    print(f"{name}: {n} episodes from {len(files)} files -> {DATA / name}")


if __name__ == "__main__":
    main(sys.argv[1])
