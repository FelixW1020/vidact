"""Build the README figures and tables from results/. Re-run whenever results change.

    uv run --with matplotlib --with numpy python make_figures.py
"""

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = Path(__file__).parent / "results"
FIG = Path(__file__).parent / "figures"
FIG.mkdir(exist_ok=True)

INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"   # categorical slots 1-4 (validated)
RAMP = ["#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#0f4a96"]  # one-hue ramp for pool size
TASKS = ["open middle drawer", "put bowl on stove", "put wine bottle on cabinet",
         "open top drawer, put bowl inside", "put bowl on cabinet", "push plate to stove",
         "put cream cheese in bowl", "turn on stove", "put bowl on plate", "put wine bottle on rack"]

plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
                     "axes.titlesize": 11, "axes.titleweight": "bold", "font.family": "DejaVu Sans"})


def style(ax, grid_axis="y"):
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def evals():
    out = {}
    for f in sorted(R.glob("eval/*/results.json")):
        rows = json.loads(f.read_text())["results"]
        out[f.parent.name] = rows
    return out


def rate(rows, task=None):
    r = [x["success"] for x in rows if task is None or x["task_id"] == task]
    return float(np.mean(r)), sum(r), len(r)


def label_of(name):
    m = re.match(r"(bc|smolvla|va)_d(\d+)(?:_p(\d+))?(.*)", name)
    if not m:                                  # probes such as hybrid_* are reported in the README only
        return None, None, None, name
    kind, d, p, rest = m.groups()
    return kind, int(d), (int(p) if p else None), rest


def fig_success(ev):
    methods = [("bc", "", "BC", BLUE), ("smolvla", "", "SmolVLA", ORANGE),
               ("va", "", "Video model → IDM", AQUA), ("va", "_fix", "… + episode-start fix", YELLOW)]
    demos = [3, 10]
    fig, ax = plt.subplots(figsize=(7.6, 3.6), dpi=160)
    w = 0.2
    for k, (kind, suffix, name, col) in enumerate(methods):
        for i, d in enumerate(demos):
            x = i + (k - 1.5) * w
            cand = {n: rows for n, rows in ev.items()
                    if label_of(n)[:2] == (kind, d) and label_of(n)[3] == suffix and len(rows) == 200}
            if not cand:
                ax.text(x, 2, "not run", rotation=90, ha="center", va="bottom", fontsize=8, color=INK2)
                continue
            n, rows = max(cand.items(), key=lambda kv: rate(kv[1])[0])     # best pool size if several
            v = rate(rows)[0] * 100
            ax.bar(x, v, w - 0.03, color=col)
            ax.text(x, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, color=INK)
    handles = [plt.Rectangle((0, 0), 1, 1, color=m[3]) for m in methods]
    ax.legend(handles, [m[2] for m in methods], frameon=False, loc="upper left", ncol=4, fontsize=8.5,
              bbox_to_anchor=(0, 1.13))
    ax.set_xticks(range(len(demos)), [f"{d} labelled demos / task" for d in demos])
    ax.set_ylim(0, 100)
    ax.set_xlim(-0.5, len(demos) - 0.5)
    ax.set_ylabel("success rate (%), 200 episodes")
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "success.png", facecolor="white")
    plt.close(fig)


def fig_prompt():
    """Action error with the true vs a wrong instruction, by moment in the episode."""
    runs = [("d10_p0", "original video model"), ("d10_p0_fix_cfg4", "with episode-start fix (guidance 4)")]
    runs = [(n, t) for n, t in runs if (R / "prompt" / n / "prompt_test.json").exists()]
    if not runs:
        return
    fig, axes = plt.subplots(1, len(runs), figsize=(8, 3.0), dpi=160, sharey=True, squeeze=False)
    for ax, (n, title) in zip(axes[0], runs):
        r = json.loads((R / "prompt" / n / "prompt_test.json").read_text())
        ts = sorted(int(t) for t in r if int(t) <= 16)
        for key, lab, col in [("err_true_prompt", "true instruction", BLUE),
                              ("err_wrong_prompt", "wrong instruction", ORANGE)]:
            ys = [r[str(t)][key] for t in ts]
            ax.plot(ts, ys, color=col, lw=2, marker="o", ms=7)
            ax.text(ts[-1] + 0.6, ys[-1], lab, va="center", fontsize=8, color=INK)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xticks(ts, [f"t={t}" + (" (still)" if t == 0 else "") for t in ts])
        ax.set_xlim(-1.5, ts[-1] + 9)
        style(ax)
    axes[0][0].set_ylabel("IDM action error,\npredicted futures")
    fig.tight_layout()
    fig.savefig(FIG / "instruction_test.png", facecolor="white")
    plt.close(fig)


def fig_hybrid(ev):
    """Same 50 episodes (inits 0-4): where does the video policy lose?"""
    if "hybrid_d10_p0_i5" not in ev:
        return
    first5 = lambda rows: rate([x for x in rows if x["init_id"] < 5])[0] * 100
    rows = [("video model → IDM", ev.get("va_d10_p0"), AQUA),
            ("… + episode-start fix", ev.get("va_d10_p0_fix"), YELLOW),
            ("BC for 16 steps, then video model → IDM", ev["hybrid_d10_p0_i5"], INK2),
            ("BC", ev.get("bc_d10"), BLUE), ("SmolVLA", ev.get("smolvla_d10"), ORANGE)]
    rows = [(n, first5(r), c) for n, r, c in rows if r]
    fig, ax = plt.subplots(figsize=(6.6, 2.7), dpi=160)
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [r[1] for r in rows], 0.62, color=[r[2] for r in rows])
    for yy, (n, v, _) in zip(y, rows):
        ax.text(v + 1, yy, f"{v:.0f}%", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, 100)
    ax.set_xlabel("success (%), 10 demos / task, same 50 episodes")
    style(ax, "x")
    fig.tight_layout()
    fig.savefig(FIG / "hybrid.png", facecolor="white")
    plt.close(fig)


def diags():
    out = {}
    for f in sorted(R.glob("diag/*/diag.json")):
        out[f.parent.name] = json.loads(f.read_text())
    return out


def fig_diag(dg, name="d3_p72"):
    if name not in dg:
        return
    l1 = dg[name]["l1"]
    rows = [("true future frames", l1["idm_real"]), ("BC (no future frames)", l1["bc"]),
            ("predicted future frames", l1["idm_pred"]), ("no motion (current frame repeated)", l1["idm_still"])]
    fig, ax = plt.subplots(figsize=(6.4, 2.5), dpi=160)
    y = np.arange(len(rows))[::-1]
    cols = [INK2, INK2, BLUE, INK2]
    ax.barh(y, [r[1] for r in rows], 0.62, color=cols)
    for yy, (n, v) in zip(y, rows):
        ax.text(v + 0.004, yy, f"{v:.3f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0.3, 0.53)
    ax.set_xlabel("action-chunk error on held-out demos (lower is better)")
    style(ax, "x")
    fig.tight_layout()
    fig.savefig(FIG / "diag_d3_p72.png", facecolor="white")
    plt.close(fig)


def fig_pool(dg):
    """Predicted-future action error vs pool size, with BC and true-future reference lines."""
    for d in (3, 10):
        pts = sorted((int(m.group(1)), v) for n, v in dg.items()
                     if (m := re.fullmatch(rf"d{d}_p(\d+)", n)))
        if len(pts) < 2:
            continue
        fig, ax = plt.subplots(figsize=(6.4, 3.0), dpi=160)
        xs = [p for p, _ in pts]
        ax.plot(xs, [v["l1"]["idm_pred"] for _, v in pts], color=BLUE, lw=2, marker="o", ms=7)
        for p, v in pts:
            ax.text(p, v["l1"]["idm_pred"] + 0.003, f"{v['l1']['idm_pred']:.3f}", ha="center", fontsize=8, color=INK)
        for key, lab in [("bc", "BC"), ("idm_real", "true future frames")]:
            ref = np.mean([v["l1"][key] for _, v in pts])
            ax.axhline(ref, color=INK2, lw=1, ls="--")
            ax.text(xs[-1], ref + 0.002, lab, ha="right", va="bottom", fontsize=8, color=INK2)
        ax.set_xticks(xs)
        ax.set_xlabel("action-free pool size (LIBERO-90 tasks, 30 videos each)")
        ax.set_ylabel("action error, predicted futures")
        style(ax)
        fig.tight_layout()
        fig.savefig(FIG / f"pool_d{d}.png", facecolor="white")
        plt.close(fig)


def fig_video_loss():
    runs = {}
    for f in sorted(R.glob("train/video_d*_p*.json")):
        m = re.fullmatch(r"video_d(\d+)_p(\d+)", f.stem)
        if m:
            log = json.loads(f.read_text())["log"]
            if log[-1]["step"] >= 6000:                       # finished runs only
                runs[(int(m.group(1)), int(m.group(2)))] = log
    if not runs:
        return
    demos = sorted({d for d, _ in runs})
    pools = sorted({p for _, p in runs})
    fig, axes = plt.subplots(1, len(demos), figsize=(6.4 if len(demos) == 1 else 8, 3.0), dpi=160, sharey=True,
                             squeeze=False)
    for ax, d in zip(axes[0], demos):
        ends = []
        for (dd, p), log in sorted(runs.items()):
            if dd != d:
                continue
            col = RAMP[min(len(RAMP) - 1, pools.index(p) * (len(RAMP) - 1) // max(1, len(pools) - 1))]
            s = [x["step"] for x in log]
            v = [x["val"] for x in log]
            ax.plot(s, v, color=col, lw=2)
            ends.append([v[-1], f"{p} pool tasks"])
        ends.sort()
        for i in range(1, len(ends)):                         # keep end labels apart
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.0045)
        for y, lab in ends:
            ax.text(6080, y, lab, va="center", fontsize=8, color=INK)
        ax.set_title(f"{d} labelled demos / task", loc="left")
        ax.set_xlabel("training step")
        ax.set_xlim(0, 7900)
        style(ax)
    axes[0][0].set_ylabel("flow-matching loss,\nheld-out demos")
    fig.tight_layout()
    fig.savefig(FIG / "video_val_loss.png", facecolor="white")
    plt.close(fig)


def per_task_table(ev):
    cols = [n for n in ["bc_d3", "smolvla_d3", "bc_d10", "smolvla_d10"] if n in ev and len(ev[n]) == 200]
    cols += sorted((n for n in ev if n.startswith("va_") and len(ev[n]) == 200),
                   key=lambda n: (label_of(n)[1], label_of(n)[3], label_of(n)[2] or 0))
    head = "| Task | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols) + "\n"
    body = ""
    for t in range(10):
        body += f"| {t}: {TASKS[t]} | " + " | ".join(f"{rate(ev[c], t)[1]}/20" for c in cols) + " |\n"
    body += "| **overall** | " + " | ".join(f"**{rate(ev[c])[0] * 100:.1f}%**" for c in cols) + " |\n"
    return head + body


if __name__ == "__main__":
    ev, dg = evals(), diags()
    fig_success(ev)
    fig_prompt()
    fig_hybrid(ev)
    fig_diag(dg)
    fig_pool(dg)
    fig_video_loss()
    (FIG / "per_task.md").write_text(per_task_table(ev))
    print(per_task_table(ev))
    print(sorted(p.name for p in FIG.iterdir()))
