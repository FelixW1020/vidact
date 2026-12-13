"""Fine-tune LTX-Video 2B (LoRA) to predict LIBERO futures from context frames and the task prompt.

    python train_video.py --demos 10 --pool 0      # target demos only
    python train_video.py --demos 10 --pool 72     # + action-free video of all 72 LIBERO-90 tasks

--pool k uses the first k tasks of a fixed random order of the LIBERO-90 tasks (nested subsets).
With a pool, half of every batch comes from the target demos and half from the pool, so every
condition sees the target demos equally often. The checkpoint with the lowest flow-matching loss
on held-out target demos (fixed noise) is kept.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model_state_dict, inject_adapter_in_model

import ltx
from common import DATA, RUNS
from idm import split

LORA_TARGETS = ["to_q", "to_k", "to_v", "to_out.0", "ff.net.0.proj", "ff.net.2"]


def pool_tasks():
    meta = np.load(DATA / "lat_pool_meta.npz")
    tasks = sorted(set(meta["task"].tolist()))
    return [tasks[i] for i in np.random.default_rng(0).permutation(len(tasks))]


class Clips:
    def __init__(self, name, keep_ep=None, keep_task=None):
        self.z = np.load(DATA / f"lat_{name}.npy", mmap_mode="r")
        m = np.load(DATA / f"lat_{name}_meta.npz")
        sel = np.ones(len(m["ep"]), bool)
        if keep_ep is not None:
            sel &= np.isin(m["ep"], list(keep_ep))
        if keep_task is not None:
            sel &= np.isin(m["task"], list(keep_task))
        self.idx = np.nonzero(sel)[0]
        self.task = m["task"]
        self.start = self.idx[m["t"][self.idx] <= 8]          # clips whose context reaches the episode start
        self.n_eps = len(set(m["ep"][self.idx].tolist()))

    def __len__(self):
        return len(self.idx)

    def batch(self, rng, n, start_frac=0.0):
        ns = int(round(n * start_frac))
        k = np.concatenate([rng.choice(self.start, ns, replace=len(self.start) < ns),
                            rng.choice(self.idx, n - ns, replace=len(self.idx) < n - ns)]).astype(int)
        k = np.sort(k)
        return torch.from_numpy(np.ascontiguousarray(self.z[k])), self.task[k].tolist()


def load_emb():
    """Prompt embeddings, plus the empty prompt "" used for text dropout and guidance."""
    emb = torch.load(DATA / "text_emb.pt")
    null = DATA / "text_null.pt"
    if not null.exists():
        torch.save(ltx.encode_text([""]), null)
    emb.update(torch.load(null))
    return emb


def text_batch(emb, prompts, dev):
    e = torch.stack([emb[p][0] for p in prompts]).to(dev)
    m = torch.stack([emb[p][1] for p in prompts]).to(dev)
    return e, m


def add_lora(tr, rank):
    cfg = LoraConfig(r=rank, lora_alpha=rank, init_lora_weights=True, target_modules=LORA_TARGETS)
    inject_adapter_in_model(cfg, tr)
    for n, p in tr.named_parameters():
        p.requires_grad = "lora_" in n
        if p.requires_grad:
            p.data = p.data.float()
    return tr


@torch.no_grad()
def val_loss(tr, clips, emb, dev, n=256):
    """Flow-matching loss on a fixed set of held-out clips with fixed noise and noise levels."""
    tr.eval()
    rng = np.random.default_rng(0)
    k = np.sort(rng.choice(clips.idx, min(n, len(clips.idx)), replace=False))
    tot = 0.0
    for s in range(0, len(k), 32):
        kk = k[s:s + 32]
        z = torch.from_numpy(np.ascontiguousarray(clips.z[kk])).to(dev).float()
        t, m = text_batch(emb, clips.task[kk].tolist(), dev)
        torch.manual_seed(1000 + s)
        with torch.autocast("cuda", torch.bfloat16):
            tot += ltx.flow_loss(tr, z, t, m).item() * len(kk)
    tr.train()
    return tot / len(k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", type=int, default=10)
    ap.add_argument("--pool", type=int, default=0)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=128)
    ap.add_argument("--from_scratch", action="store_true", help="random-init transformer (no web video)")
    ap.add_argument("--start_frac", type=float, default=0.0,
                    help="share of each target batch drawn from episode-start clips (context reaches t=0)")
    ap.add_argument("--text_drop", type=float, default=0.0,
                    help="probability of replacing the instruction with the empty prompt (enables guidance)")
    ap.add_argument("--out")
    a = ap.parse_args()
    out = Path(a.out or RUNS / f"video_d{a.demos}_p{a.pool}{'_scratch' if a.from_scratch else ''}")
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    tr_split, va_split, _ = split(a.demos)
    ep_id = lambda paths: {int(Path(p).stem.split("_")[1]) for v in paths.values() for p in v}
    target = Clips("goal", keep_ep=ep_id(tr_split))
    val = Clips("goal", keep_ep=ep_id(va_split))
    ptasks = pool_tasks()[: a.pool] if a.pool else []
    pool = Clips("pool", keep_task=ptasks) if a.pool else None
    emb = load_emb()
    print(f"target clips {len(target)} ({target.n_eps} eps), val {len(val)}, "
          f"pool {len(pool) if pool else 0} ({pool.n_eps if pool else 0} eps, {a.pool} tasks)", flush=True)

    tr = ltx.load_transformer(dev)
    if a.from_scratch:
        tr = type(tr).from_config(tr.config).to(dev, torch.bfloat16)
    if a.from_scratch:
        for p in tr.parameters():
            p.data = p.data.float()
        params = list(tr.parameters())
    else:
        add_lora(tr, a.rank)
        params = [p for p in tr.parameters() if p.requires_grad]
    tr.enable_gradient_checkpointing()
    tr.train()
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0 if not a.from_scratch else 0.01)
    warm = 300
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    log, best, t0 = [], 1e9, time.time()
    v0 = val_loss(tr, val, emb, dev)
    log.append(dict(step=0, val=v0))
    print(json.dumps(log[-1]), flush=True)
    for step in range(1, a.steps + 1):
        if pool is not None:
            z1, p1 = target.batch(rng, a.bs // 2, a.start_frac)
            z2, p2 = pool.batch(rng, a.bs - a.bs // 2)
            z, prompts = torch.cat([z1, z2]), p1 + p2
        else:
            z, prompts = target.batch(rng, a.bs, a.start_frac)
        z = z.to(dev).float()
        if a.text_drop:
            prompts = ["" if rng.random() < a.text_drop else q for q in prompts]
        t, m = text_batch(emb, prompts, dev)
        with torch.autocast("cuda", torch.bfloat16):
            loss = ltx.flow_loss(tr, z, t, m)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0:
            print(f"step {step} loss {loss.item():.4f} {(time.time() - t0) / step:.2f}s/step", flush=True)
        if step % 1000 == 0 or step == a.steps:
            v = val_loss(tr, val, emb, dev)
            log.append(dict(step=step, train=loss.item(), val=v, sec=time.time() - t0))
            print(json.dumps(log[-1]), flush=True)
            if v < best:
                best = v
                sd = (tr.state_dict() if a.from_scratch else get_peft_model_state_dict(tr))
                torch.save({k: x.detach().to(torch.bfloat16).cpu() for k, x in sd.items()}, out / "best.pt")
            (out / "log.json").write_text(json.dumps(dict(args=vars(a), pool_tasks=ptasks, log=log), indent=1))


def load_trained(run_dir, dev="cuda"):
    run_dir = Path(run_dir)
    args = json.loads((run_dir / "log.json").read_text())["args"]
    tr = ltx.load_transformer(dev)
    sd = torch.load(run_dir / "best.pt", map_location="cpu")
    if args.get("from_scratch"):
        tr.load_state_dict(sd)
    else:
        from peft import set_peft_model_state_dict
        cfg = LoraConfig(r=args["rank"], lora_alpha=args["rank"], target_modules=LORA_TARGETS)
        inject_adapter_in_model(cfg, tr)
        set_peft_model_state_dict(tr, sd)
    return tr.to(dev, torch.bfloat16).eval()


if __name__ == "__main__":
    main()
