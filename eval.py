"""Closed-loop evaluation on LIBERO-Goal.

    python eval.py bc    --idm RUNS/bc_d10_s0/best.pt                         --out RUNS/eval/bc_d10
    python eval.py smolvla --idm RUNS/smolvla_d10/checkpoints/last/pretrained_model --out RUNS/eval/smolvla_d10
    python eval.py video --idm RUNS/idm_d10_s0/best.pt --video RUNS/video_d10_p72 --out RUNS/eval/va_d10_p72

Every policy runs the same episodes: the first --inits of LIBERO's fixed initial states for each of
the 10 tasks. Writes results.json (one row per episode) and prints success per task.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

import sim
from policy import BCPolicy, HybridPolicy, SmolVLAPolicy, VideoPolicy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["bc", "video", "smolvla", "hybrid"])
    ap.add_argument("--idm", help="IDM/BC checkpoint, or the SmolVLA pretrained_model dir")
    ap.add_argument("--video")
    ap.add_argument("--bc", help="hybrid only: BC checkpoint used for the first --bc_steps steps")
    ap.add_argument("--bc_steps", type=int, default=16)
    ap.add_argument("--inits", type=int, default=20)
    ap.add_argument("--first_init", type=int, default=0)
    ap.add_argument("--tasks", default="0,1,2,3,4,5,6,7,8,9")
    ap.add_argument("--replan", type=int, default=8)
    ap.add_argument("--steps", type=int, default=12, help="video sampling steps")
    ap.add_argument("--cfg", type=float, default=1.0, help="video guidance scale (needs a --text_drop model)")
    ap.add_argument("--envs", type=int, default=20)
    ap.add_argument("--keep", type=int, default=0, help="save this many predictions for figures")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pol = (BCPolicy(a.idm) if a.kind == "bc" else SmolVLAPolicy(a.idm) if a.kind == "smolvla"
           else VideoPolicy(a.video, a.idm, a.steps, a.keep, a.cfg))
    if a.kind == "hybrid":
        pol = HybridPolicy(BCPolicy(a.bc), pol, a.bc_steps)
    tasks = [int(t) for t in a.tasks.split(",")]
    jobs = [(t, i) for t in tasks for i in range(a.first_init, a.first_init + a.inits)]
    t0 = time.time()
    res = sim.run(pol, jobs, n_envs=a.envs, replan=a.replan,
                  log=lambda s: print(f"[{time.time() - t0:.0f}s] {s}", flush=True))
    (out / "results.json").write_text(json.dumps(dict(args=vars(a), results=res,
                                                      sec=time.time() - t0), indent=1))
    for t in tasks:
        r = [x["success"] for x in res if x["task_id"] == t]
        print(f"task {t}: {np.mean(r):.2f} ({sum(r)}/{len(r)})")
    print(f"overall {np.mean([x['success'] for x in res]):.3f}  in {time.time() - t0:.0f}s")
    if a.kind in ("video", "hybrid") and a.keep:
        np.savez_compressed(out / "predictions.npz", **{f"p{i}_{k}": v for i, d in enumerate(pol.kept)
                                                         for k, v in d.items() if k != "job"})


if __name__ == "__main__":
    main()
