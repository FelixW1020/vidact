"""Closed-loop probe: run a few episodes of one task with the video policy and BC, recording frames,
action sizes and end-effector travel, to see *how* the video policy fails.

    python probe.py --video RUNS/video_d10_p0 --idm RUNS/idm_d10_s0/best.pt --bc RUNS/bc_d10_s0/best.pt \
        --task 7 --inits 4 --out RUNS/probe/d10_p0_t7
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

import sim
from policy import BCPolicy, VideoPolicy


class Logged:
    """Wrap a policy and log the size of every action chunk it returns."""

    def __init__(self, pol):
        self.pol, self.norms = pol, []

    def plan(self, hists, jobs):
        out = self.pol.plan(hists, jobs)
        for c in out:
            self.norms.append(float(np.abs(np.asarray(c)[:8, :6]).mean()))
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--idm", required=True)
    ap.add_argument("--bc", required=True)
    ap.add_argument("--task", type=int, default=7)
    ap.add_argument("--inits", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(a.task, i) for i in range(a.inits)]
    report = {}
    for name, pol in [("bc", Logged(BCPolicy(a.bc))), ("video", Logged(VideoPolicy(a.video, a.idm, 12, 0)))]:
        res = sim.run(pol, jobs, n_envs=a.inits, record=True)
        report[name] = dict(success=[r["success"] for r in res], steps=[r["steps"] for r in res],
                            mean_abs_arm_action=float(np.mean(pol.norms)))
        for r in res:
            f = r["frames"]
            pick = np.linspace(0, len(f) - 1, 8).astype(int)
            Image.fromarray(np.concatenate([f[k][::2, ::2] for k in pick], 1)).save(
                out / f"{name}_init{r['init_id']}.png")
        print(name, report[name], flush=True)
    (out / "probe.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
