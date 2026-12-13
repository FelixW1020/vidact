"""Side-by-side rollout GIF of several policies on the same LIBERO-Goal episode.

    python rollout_gifs.py --task 7 --init 0 --out RUNS/gifs/task7_init0.gif \
        --policy "BC=bc:RUNS/bc_d10_s0/best.pt" \
        --policy "video model -> IDM=video:RUNS/video_d10_p0:RUNS/idm_d10_s0/best.pt:1" \
        --policy "with start fix=video:RUNS/video_d10_p0_fix:RUNS/idm_d10_s0/best.pt:4"
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import sim
from policy import BCPolicy, VideoPolicy


def build(spec):
    kind, *rest = spec.split(":")
    if kind == "bc":
        return BCPolicy(rest[0])
    return VideoPolicy(rest[0], rest[1], 12, 0, float(rest[2]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, required=True)
    ap.add_argument("--init", type=int, default=0)
    ap.add_argument("--policy", action="append", required=True, help="label=kind:args")
    ap.add_argument("--every", type=int, default=3, help="keep every n-th frame")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    runs, meta = [], {}
    for p in a.policy:
        label, spec = p.split("=", 1)
        r = sim.run(build(spec), [(a.task, a.init)], n_envs=1, record=True)[0]
        runs.append((label, r))
        meta[label] = dict(success=r["success"], steps=r["steps"])
        print(label, meta[label], flush=True)
    n = max(len(r["frames"]) for _, r in runs)
    frames = []
    for k in range(0, n, a.every):
        tiles = []
        for label, r in runs:
            f = r["frames"][min(k, len(r["frames"]) - 1)]
            im = Image.fromarray(f).resize((192, 192))
            canvas = Image.new("RGB", (192, 222), "white")
            canvas.paste(im, (0, 30))
            d = ImageDraw.Draw(canvas)
            d.text((6, 4), label, fill=(31, 31, 31))
            done = k >= len(r["frames"]) - 1
            status = ("success" if r["success"] else "timeout") if done else f"step {k}"
            d.text((6, 16), status, fill=(0, 140, 90) if done and r["success"] else (107, 107, 107))
            tiles.append(np.array(canvas))
        frames.append(Image.fromarray(np.concatenate(tiles, 1)))
    frames += [frames[-1]] * 10
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=80, loop=0, optimize=True)
    (out.with_suffix(".json")).write_text(json.dumps(dict(task=a.task, init=a.init, runs=meta), indent=1))


if __name__ == "__main__":
    main()
