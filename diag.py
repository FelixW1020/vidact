"""Offline check of the video-action chain on held-out LIBERO-Goal demos.

For moments in held-out demos, compare action-chunk error of
  idm_real  : IDM fed the true future frames (upper bound for the video model)
  idm_pred  : IDM fed the video model's predicted frames (the policy)
  idm_still : IDM fed the current frame as every future (no-motion floor)
  bc        : the BC control
and the PSNR of predicted vs true futures. Saves real/predicted frame grids.

    python diag.py --video RUN --idm IDM.pt --bc BC.pt --out DIR
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import ltx
from common import CTX, FUTURE_AT, HORIZON
from idm import load as load_idm
from idm import small, split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--idm", required=True)
    ap.add_argument("--bc", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--times", default="16,48,80,112")
    ap.add_argument("--steps", type=int, default=12)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from train_video import load_trained
    vae, tr = ltx.load_vae(), load_trained(a.video)
    idm, _ = load_idm(a.idm)
    bc, bc_tasks = load_idm(a.bc)
    from common import DATA
    emb = torch.load(DATA / "text_emb.pt")
    gen = torch.Generator(device="cuda").manual_seed(0)

    _, val, _ = split(3)
    samples = []
    for task, paths in val.items():
        for p in paths:
            z = np.load(p)
            T = len(z["action"])
            for t in map(int, a.times.split(",")):
                if t + HORIZON >= T:
                    continue
                idx = np.clip(np.arange(t - CTX + 1, t + 1), 0, T - 1)
                samples.append(dict(task=task, ctx=z["agent"][idx], fut=z["agent"][[t + d for d in FUTURE_AT]],
                                    wrist=z["wrist"][t], state=z["state"][t],
                                    action=z["action"][t:t + HORIZON]))
    print(len(samples), "samples", flush=True)

    errs = {k: [] for k in ["idm_real", "idm_pred", "idm_still", "bc"]}
    grip = {k: [] for k in errs}
    psnr = []
    for s in range(0, len(samples), 16):
        bt = samples[s:s + 16]
        b = len(bt)
        ctx = torch.from_numpy(np.stack([x["ctx"] for x in bt])).cuda()
        te = torch.stack([emb[x["task"]][0] for x in bt]).cuda()
        tm = torch.stack([emb[x["task"]][1] for x in bt]).cuda()
        pred = ltx.predict(vae, tr, ctx, te, tm, steps=a.steps, gen=gen)[:, [d - 1 for d in FUTURE_AT]]
        pred = torch.nn.functional.interpolate(
            pred.flatten(0, 1).permute(0, 3, 1, 2).float(), size=(128, 128), mode="bilinear",
            antialias=True).round().clamp(0, 255).byte().view(b, len(FUTURE_AT), 3, 128, 128)
        real = torch.from_numpy(np.stack([small(x["fut"]) for x in bt])).permute(0, 1, 4, 2, 3).cuda()
        nowa = small(np.stack([x["ctx"][-1] for x in bt]))
        noww = small(np.stack([x["wrist"] for x in bt]))
        now = torch.from_numpy(np.stack([nowa, noww], 1)).permute(0, 1, 4, 2, 3).cuda()
        still = now[:, :1].expand(-1, len(FUTURE_AT), -1, -1, -1)
        state = torch.from_numpy(np.stack([x["state"] for x in bt])).cuda().float()
        tgt = torch.from_numpy(np.stack([x["action"] for x in bt])).cuda().float()
        mse = ((pred.float() - real.float()) ** 2).mean((2, 3, 4))
        psnr += (10 * torch.log10(255 ** 2 / mse)).mean(1).tolist()
        with torch.no_grad():
            outs = dict(idm_real=idm(torch.cat([now, real], 1), state),
                        idm_pred=idm(torch.cat([now, pred], 1), state),
                        idm_still=idm(torch.cat([now, still], 1), state),
                        bc=bc(now, state, torch.tensor([bc_tasks.index(x["task"]) for x in bt]).cuda()))
        for k, o in outs.items():
            n = (idm if k != "bc" else bc)
            errs[k] += (o[..., :6] - n.norm(tgt)[..., :6]).abs().mean((1, 2)).tolist()
            grip[k] += ((n.unnorm(o)[..., 6] >= 0) == (tgt[..., 6] >= 0)).float().mean(1).tolist()
        if s < 64:
            for i in range(0, b, 4):
                rows = [np.concatenate(list(real[i].permute(0, 2, 3, 1).cpu().numpy()), 1),
                        np.concatenate(list(pred[i].permute(0, 2, 3, 1).cpu().numpy()), 1)]
                Image.fromarray(np.concatenate(rows, 0)).save(out / f"grid_{s + i:03d}.png")
        print(f"{s + b}/{len(samples)}", {k: round(float(np.mean(v)), 4) for k, v in errs.items()},
              "psnr", round(float(np.mean(psnr)), 2), flush=True)
    res = dict(l1={k: float(np.mean(v)) for k, v in errs.items()},
               grip={k: float(np.mean(v)) for k, v in grip.items()}, psnr=float(np.mean(psnr)), n=len(samples))
    print(json.dumps(res, indent=1))
    (out / "diag.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
