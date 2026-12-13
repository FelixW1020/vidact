"""Predict futures with a trained video model on the labelled training demos, for IDM training.

    python gen_preds.py --video RUN --demos 3 --stride 2 --out preds.npz

Episode numbering matches idm.Episodes(split(demos)[0]) so idm.py --preds can look them up.
"""

import argparse
import time

import numpy as np
import torch

import ltx
from common import CTX, DATA, FUTURE_AT, HORIZON
from idm import split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--demos", type=int, default=3)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from train_video import load_trained
    vae, tr = ltx.load_vae(), load_trained(a.video)
    emb = torch.load(DATA / "text_emb.pt")
    gen = torch.Generator(device="cuda").manual_seed(1)
    train, _, _ = split(a.demos)
    jobs, frames, prompts = [], [], []
    for e, (task, p) in enumerate((t, p) for t, ps in train.items() for p in ps):
        agent = np.load(p)["agent"]
        frames.append(agent)
        T = len(agent)
        jobs += [(e, t) for t in range(0, T - 1, a.stride)]
        prompts.append(task)
    print(len(jobs), "moments", flush=True)
    E, Tt, F = [], [], []
    t0 = time.time()
    for s in range(0, len(jobs), 16):
        bt = jobs[s:s + 16]
        ctx = np.stack([frames[e][np.clip(np.arange(t - CTX + 1, t + 1), 0, len(frames[e]) - 1)] for e, t in bt])
        te = torch.stack([emb[prompts[e]][0] for e, _ in bt]).cuda()
        tm = torch.stack([emb[prompts[e]][1] for e, _ in bt]).cuda()
        pred = ltx.predict(vae, tr, torch.from_numpy(ctx).cuda(), te, tm, steps=a.steps, gen=gen)
        pred = pred[:, [d - 1 for d in FUTURE_AT]]
        b = len(bt)
        pred = torch.nn.functional.interpolate(
            pred.flatten(0, 1).permute(0, 3, 1, 2).float(), size=(128, 128), mode="bilinear",
            antialias=True).round().clamp(0, 255).byte().view(b, len(FUTURE_AT), 3, 128, 128)
        F.append(pred.permute(0, 1, 3, 4, 2).cpu().numpy())
        E += [e for e, _ in bt]
        Tt += [t for _, t in bt]
        if (s // 16) % 20 == 0:
            print(f"{s + b}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    np.savez(a.out, ep=np.array(E), t=np.array(Tt), fut=np.concatenate(F))
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    assert HORIZON == 16
    main()
