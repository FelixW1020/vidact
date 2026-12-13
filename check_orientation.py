"""Dataset vs simulator: first frames side by side, and a demo's actions replayed open-loop."""
import numpy as np
from PIL import Image
from common import DATA
from sim import Pool, suite

if __name__ == "__main__":
    s = suite()
    langs = [s.get_task(i).language for i in range(10)]
    eps = sorted((DATA / "goal").glob("ep_*.npz"))
    rows, wins = [], 0
    p = Pool(10)
    picks = {}
    for e in eps:
        z = np.load(e)
        t = str(z["task"])
        if t in langs and langs.index(t) not in picks:
            picks[langs.index(t)] = z
    jobs = [(k, 0) for k in sorted(picks)]
    obs = p.reset(jobs)
    T = max(len(picks[k]["action"]) for k, _ in jobs)
    done = [False] * len(jobs)
    for step in range(T):
        idx = [i for i, (k, _) in enumerate(jobs) if not done[i] and step < len(picks[k]["action"])]
        if not idx:
            break
        outs = p.step(idx, [picks[jobs[i][0]]["action"][step] for i in idx])
        for i, (o, d) in zip(idx, outs):
            done[i] = done[i] or d
    for (k, _), o in zip(jobs, obs):
        rows.append(np.concatenate([picks[k]["agent"][0], o["agent"]], 1))
        print(k, langs[k], "| replay success:", done[jobs.index((k, 0))],
              "| state data", np.round(picks[k]["state"][0], 3), "sim", np.round(o["state"], 3))
    Image.fromarray(np.concatenate(rows[:4], 0)).save("/tmp/orient.png")
    p.close()
