"""Encode every 25-frame training clip with the LTX VAE once, and every task prompt with T5 once.

    python cache_latents.py text
    python cache_latents.py goal          # -> DATA/lat_goal.npy  + DATA/lat_goal_meta.npz
    python cache_latents.py pool          # -> DATA/lat_pool.npy  + DATA/lat_pool_meta.npz

A clip is "now" = t with frames t-8 .. t+16 (indices clamped to the episode), for t = 0, 4, 8, ...
for the target demos and t = 0, 8, 16, ... for the pool, which also keeps only the first 30
episodes of each task (the VAE runs at ~4 clips/s; this keeps the pool to ~40k clips).
Latents are (128, 4, 16, 16) float16, normalized as the transformer expects.
"""

import sys
import time

import numpy as np
import torch

import ltx
from common import CTX, DATA, HORIZON

STRIDE = {"goal": 4, "pool": 8}
POOL_PER_TASK = 30


def episodes(name):
    eps = sorted((DATA / name).glob("ep_*.npz"))
    if name != "pool":
        return eps
    seen, keep = {}, []
    for p in eps:
        t = str(np.load(p)["task"])
        if seen.get(t, 0) < POOL_PER_TASK:
            seen[t] = seen.get(t, 0) + 1
            keep.append(p)
    return keep


def clips(agent, stride):
    T = len(agent)
    for t in range(0, T, stride):
        idx = np.clip(np.arange(t - (CTX - 1), t + HORIZON + 1), 0, T - 1)
        yield t, agent[idx]


def main(name):
    if name == "text":
        prompts = set()
        for s in ("goal", "pool"):
            for p in episodes(s):
                prompts.add(str(np.load(p)["task"]))
        emb = ltx.encode_text(sorted(prompts))
        torch.save(emb, DATA / "text_emb.pt")
        print(len(emb), "prompts")
        return
    vae = ltx.load_vae()
    eps = episodes(name)
    n = 0
    for p in eps:
        T = int(np.load(p, mmap_mode="r")["action"].shape[0])
        n += len(range(0, T, STRIDE[name]))
    out = np.lib.format.open_memmap(DATA / f"lat_{name}.npy", "w+", np.float16, (n, 128, 4, 16, 16))
    meta = dict(ep=np.zeros(n, np.int32), t=np.zeros(n, np.int32), task=[])
    k, t0, buf = 0, time.time(), []

    def flush():
        nonlocal k, buf
        x = torch.from_numpy(np.stack([b[2] for b in buf])).cuda()
        z = ltx.encode(vae, x).float().cpu().numpy().astype(np.float16)
        out[k:k + len(buf)] = z
        for j, (e, t, _, task) in enumerate(buf):
            meta["ep"][k + j], meta["t"][k + j] = e, t
            meta["task"].append(task)
        k += len(buf)
        buf = []

    for i, p in enumerate(eps):
        z = np.load(p)
        e = int(p.stem.split("_")[1])
        for t, c in clips(z["agent"], STRIDE[name]):
            buf.append((e, t, c, str(z["task"])))
            if len(buf) == 32:
                flush()
        if i % 100 == 0:
            print(f"{i}/{len(eps)} episodes, {k}/{n} clips, {time.time() - t0:.0f}s", flush=True)
    if buf:
        flush()
    out.flush()
    np.savez(DATA / f"lat_{name}_meta.npz", ep=meta["ep"], t=meta["t"], task=np.array(meta["task"]))
    print(f"{name}: {k} clips in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1])
