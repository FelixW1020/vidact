"""Does the video model listen to the instruction? Predict held-out moments with the true instruction
and with another task's instruction, and compare.

At the start of a LIBERO-Goal episode every task looks the same, so only the text can say which
goal to move toward. Reports, per moment time t: mean pixel change between the two predictions, and
the IDM's action error with the true vs the wrong instruction.

    python prompt_test.py --video RUN --idm IDM.pt --demos 10 --out DIR
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import ltx
from common import CTX, FUTURE_AT, HORIZON
from idm import load as load_idm
from idm import small, split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--idm", required=True)
    ap.add_argument("--demos", type=int, default=3)
    ap.add_argument("--times", default="0,8,16,48")
    ap.add_argument("--cfg", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from common import DATA
    from train_video import load_trained
    vae, tr = ltx.load_vae(), load_trained(a.video)
    idm, _ = load_idm(a.idm)
    from train_video import load_emb
    emb = load_emb()
    _, val, _ = split(a.demos)
    tasks = sorted(val)
    res = {}
    for t in map(int, a.times.split(",")):
        rows = []
        for task, paths in val.items():
            wrong = tasks[(tasks.index(task) + 5) % len(tasks)]
            for p in paths:
                z = np.load(p)
                if t + HORIZON >= len(z["action"]):
                    continue
                idx = np.clip(np.arange(t - CTX + 1, t + 1), 0, None)
                rows.append(dict(task=task, wrong=wrong, ctx=z["agent"][idx], wrist=z["wrist"][t],
                                 state=z["state"][t], action=z["action"][t:t + HORIZON]))
        diff, err_true, err_wrong = [], [], []
        for s in range(0, len(rows), 16):
            bt = rows[s:s + 16]
            b = len(bt)
            ctx = torch.from_numpy(np.stack([x["ctx"] for x in bt])).cuda()
            preds = []
            for key in ("task", "wrong"):
                te = torch.stack([emb[x[key]][0] for x in bt]).cuda()
                tm = torch.stack([emb[x[key]][1] for x in bt]).cuda()
                gen = torch.Generator(device="cuda").manual_seed(s)       # same noise for both prompts
                f = ltx.predict(vae, tr, ctx, te, tm, gen=gen, cfg=a.cfg, null=emb[""])[:, [d - 1 for d in FUTURE_AT]]
                preds.append(torch.nn.functional.interpolate(
                    f.flatten(0, 1).permute(0, 3, 1, 2).float(), size=(128, 128), mode="bilinear",
                    antialias=True).round().clamp(0, 255).byte().view(b, len(FUTURE_AT), 3, 128, 128))
            diff += (preds[0].float() - preds[1].float()).abs().mean((1, 2, 3, 4)).tolist()
            nowa = small(np.stack([x["ctx"][-1] for x in bt]))
            noww = small(np.stack([x["wrist"] for x in bt]))
            now = torch.from_numpy(np.stack([nowa, noww], 1)).permute(0, 1, 4, 2, 3).cuda()
            state = torch.from_numpy(np.stack([x["state"] for x in bt])).cuda().float()
            tgt = idm.norm(torch.from_numpy(np.stack([x["action"] for x in bt])).cuda().float())
            with torch.no_grad():
                for pr, acc in ((preds[0], err_true), (preds[1], err_wrong)):
                    o = idm(torch.cat([now, pr], 1), state)
                    acc += (o[..., :6] - tgt[..., :6]).abs().mean((1, 2)).tolist()
        res[t] = dict(n=len(rows), pixel_change=float(np.mean(diff)), err_true_prompt=float(np.mean(err_true)),
                      err_wrong_prompt=float(np.mean(err_wrong)))
        print(t, res[t], flush=True)
    (out / "prompt_test.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
