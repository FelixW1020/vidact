"""Inverse dynamics model (IDM) and a same-architecture behaviour-cloning (BC) baseline.

IDM:  real frames now (front + wrist) + front frames at t+4, t+8, t+12, t+16 + state -> 16 actions
BC:   real frames now (front + wrist) + state + task id                             -> 16 actions

At test time the IDM's future frames come from the video model. The BC model is the same network
without the future frames (it gets the task id instead, since one model serves all ten tasks); it
is the "no video model" control.

Train:   python idm.py train --kind idm --demos 10 --out RUNS/idm_d10
"""

import argparse
import io
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image, ImageFilter

from common import DATA, FUTURE_AT, HORIZON, IDM_RES, RUNS

# ---------------------------------------------------------------- data


def goal_episodes():
    """{task: [paths sorted by episode index]} for the LIBERO-Goal demos."""
    by_task = {}
    for p in sorted((DATA / "goal").glob("ep_*.npz")):
        with np.load(p) as z:
            by_task.setdefault(str(z["task"]), []).append(p)
    return dict(sorted(by_task.items()))


def split(n_demos, n_val=5):
    """First n_demos demos of each task train; the last n_val of each task pick checkpoints."""
    eps = goal_episodes()
    train = {t: v[:n_demos] for t, v in eps.items()}
    val = {t: v[-n_val:] for t, v in eps.items()}
    return train, val, list(eps)


def small(frames, res=IDM_RES):
    if frames.shape[1] == res:
        return frames
    t = torch.from_numpy(frames).permute(0, 3, 1, 2).float()
    t = F.interpolate(t, size=(res, res), mode="bilinear", antialias=True, align_corners=False)
    return t.round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()


class Episodes:
    """All frames of a set of episodes, held in memory at IDM resolution."""

    def __init__(self, by_task, tasks):
        self.eps = []
        for t, paths in by_task.items():
            for p in paths:
                with np.load(p) as z:
                    self.eps.append(dict(agent=small(z["agent"]), wrist=small(z["wrist"]),
                                         state=z["state"], action=z["action"],
                                         task=tasks.index(t)))
        self.index = [(e, i) for e, ep in enumerate(self.eps) for i in range(len(ep["action"]))]


def damage(img, rng):
    """One random cheap corruption at a random level (training arm B of the robustness study)."""
    kind = rng.choice(["blur", "lowres", "jpeg", "noise"])
    lvl = rng.uniform(0.2, 1.0)
    im = Image.fromarray(img)
    if kind == "blur":
        im = im.filter(ImageFilter.GaussianBlur(0.5 + 2.5 * lvl))
    elif kind == "lowres":
        s = max(8, int(IDM_RES * (1 - 0.8 * lvl)))
        im = im.resize((s, s), Image.BILINEAR).resize((IDM_RES, IDM_RES), Image.BILINEAR)
    elif kind == "jpeg":
        b = io.BytesIO()
        im.save(b, "JPEG", quality=int(60 - 55 * lvl))
        im = Image.open(b).convert("RGB")
    else:
        a = np.asarray(im).astype(np.float32) + rng.normal(0, 25 * lvl, img.shape)
        return a.clip(0, 255).astype(np.uint8)
    return np.asarray(im)


class Samples(torch.utils.data.Dataset):
    def __init__(self, eps: Episodes, train=True, p_damage=0.5, preds=None, p_pred=0.5):
        self.e, self.train, self.p = eps, train, p_damage
        self.preds, self.p_pred = preds or {}, p_pred       # {(episode, t): (4, H, W, 3) predicted futures}

    def __len__(self):
        return len(self.e.index)

    def __getitem__(self, k):
        e, i = self.e.index[k]
        ep = self.e.eps[e]
        T = len(ep["action"])
        rng = np.random.default_rng() if self.train else np.random.default_rng(k)
        fut = [ep["agent"][min(i + d, T - 1)] for d in FUTURE_AT]
        if self.train and (e, i) in self.preds and rng.random() < self.p_pred:
            fut = list(self.preds[(e, i)])
        elif self.train and rng.random() < self.p:
            fut = [damage(f, rng) for f in fut]
        idx = np.minimum(np.arange(i, i + HORIZON), T - 1)
        pad = np.arange(i, i + HORIZON) >= T
        imgs = np.stack([ep["agent"][i], ep["wrist"][i], *fut])         # (6, H, W, 3)
        imgs = torch.from_numpy(imgs).permute(0, 3, 1, 2)
        if self.train:                                                   # one shift for all frames
            imgs = shift(imgs, rng)
        return dict(imgs=imgs, state=torch.from_numpy(ep["state"][i]),
                    action=torch.from_numpy(ep["action"][idx]), pad=torch.from_numpy(pad),
                    task=ep["task"])


def shift(x, rng, pad=6):
    """Same random translation for every frame of a sample (separate shifts fake motion)."""
    n, c, h, w = x.shape
    x = F.pad(x.float(), (pad,) * 4, mode="replicate")
    dy, dx = rng.integers(0, 2 * pad + 1, 2)
    return x[:, :, dy:dy + h, dx:dx + w].byte()


# ---------------------------------------------------------------- model


class Net(nn.Module):
    def __init__(self, kind, n_tasks, stats):
        super().__init__()
        self.kind = kind
        r = torchvision.models.resnet18(weights="IMAGENET1K_V1")
        r.fc = nn.Identity()
        self.enc = r
        self.n_img = 2 + (len(FUTURE_AT) if kind == "idm" else 0)
        self.slot = nn.Parameter(torch.zeros(self.n_img, 512))          # which frame is which
        self.task = nn.Embedding(n_tasks, 128) if kind == "bc" else None
        d_in = self.n_img * 512 + 8 + (128 if kind == "bc" else 0)
        self.head = nn.Sequential(nn.Linear(d_in, 1024), nn.GELU(), nn.Dropout(0.1),
                                  nn.Linear(1024, 1024), nn.GELU(), nn.Linear(1024, HORIZON * 7))
        for k, v in stats.items():
            self.register_buffer(k, torch.as_tensor(v, dtype=torch.float32))
        self.register_buffer("im_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("im_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, imgs, state, task=None):
        b = imgs.shape[0]
        imgs = imgs[:, : self.n_img].flatten(0, 1).float() / 255
        f = self.enc((imgs - self.im_mean) / self.im_std).view(b, self.n_img, 512) + self.slot
        x = [f.flatten(1), (state - self.s_mean) / self.s_std]
        if self.kind == "bc":
            x.append(self.task(task))
        out = self.head(torch.cat(x, 1)).view(b, HORIZON, 7)
        return out                                                       # normalized actions

    def unnorm(self, a):
        return a * self.a_std + self.a_mean

    def norm(self, a):
        return (a - self.a_mean) / self.a_std


def loss_fn(net, batch, dev):
    out = net(batch["imgs"].to(dev), batch["state"].to(dev), batch["task"].to(dev))
    tgt = net.norm(batch["action"].to(dev))
    m = (~batch["pad"].to(dev)).float()[..., None]
    return ((out - tgt).abs() * m).sum() / (m.sum() * 7)


@torch.no_grad()
def evaluate(net, loader, dev):
    """Mean L1 error in raw action units (dims 0-5) and gripper sign accuracy, non-padded steps."""
    net.eval()
    err, acc, n = 0.0, 0.0, 0
    for b in loader:
        a = net.unnorm(net(b["imgs"].to(dev), b["state"].to(dev), b["task"].to(dev)))
        t = b["action"].to(dev)
        m = ~b["pad"].to(dev)
        err += (a[..., :6] - t[..., :6]).abs().mean(-1)[m].sum().item()
        acc += (torch.sign(a[..., 6]) == torch.sign(t[..., 6]))[m].sum().item()
        n += m.sum().item()
    net.train()
    return err / n, acc / n


def load_preds(path):
    z = np.load(path)
    return {(int(e), int(t)): f for e, t, f in zip(z["ep"], z["t"], z["fut"])}


def train(kind, demos, out, steps=30000, bs=64, seed=0, preds=None):
    torch.manual_seed(seed)
    random.seed(seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tr, va, tasks = split(demos)
    E_tr, E_va = Episodes(tr, tasks), Episodes(va, tasks)
    acts = np.concatenate([e["action"] for e in E_tr.eps])
    states = np.concatenate([e["state"] for e in E_tr.eps])
    stats = dict(a_mean=acts.mean(0), a_std=acts.std(0) + 1e-3,
                 s_mean=states.mean(0), s_std=states.std(0) + 1e-3)
    stats["a_mean"][6], stats["a_std"][6] = 0.0, 1.0                     # gripper stays +-1
    dev = "cuda"
    net = Net(kind, len(tasks), stats).to(dev)
    dl = torch.utils.data.DataLoader(Samples(E_tr, preds=load_preds(preds) if preds else None), bs, shuffle=True, num_workers=12,
                                     drop_last=True, persistent_workers=True)
    vl = torch.utils.data.DataLoader(Samples(E_va, train=False), 256, num_workers=8)
    enc = list(net.enc.parameters())
    rest = [p for n, p in net.named_parameters() if not n.startswith("enc.")]
    opt = torch.optim.AdamW([{"params": enc, "lr": 1e-4}, {"params": rest, "lr": 3e-4}],
                            weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [1e-4, 3e-4], total_steps=steps, pct_start=0.05)
    best, log, step = 1e9, [], 0
    while step < steps:
        for b in dl:
            with torch.autocast("cuda", torch.bfloat16):
                loss = loss_fn(net, b, dev)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 2000 == 0 or step == steps:
                err, acc = evaluate(net, vl, dev)
                log.append(dict(step=step, loss=loss.item(), val_l1=err, val_grip=acc))
                print(json.dumps(log[-1]), flush=True)
                if err < best:
                    best = err
                    torch.save(dict(state=net.state_dict(), kind=kind, tasks=tasks, stats=stats),
                               out / "best.pt")
            if step >= steps:
                break
    (out / "log.json").write_text(json.dumps(dict(kind=kind, demos=demos, log=log), indent=1))


def load(path, dev="cuda"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = Net(ck["kind"], len(ck["tasks"]), ck["stats"])
    net.load_state_dict(ck["state"])
    return net.to(dev).eval(), ck["tasks"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train"])
    ap.add_argument("--kind", choices=["idm", "bc"], default="idm")
    ap.add_argument("--demos", type=int, default=10)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--preds", help="npz from gen_preds.py: predicted futures replace true ones half the time")
    ap.add_argument("--out")
    a = ap.parse_args()
    train(a.kind, a.demos, a.out or RUNS / f"{a.kind}_d{a.demos}_s{a.seed}", a.steps, seed=a.seed,
          preds=a.preds)
