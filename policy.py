"""Policies for sim.run: the video-action policy (video model -> IDM) and the BC control."""

import numpy as np
import torch

import ltx
from common import CTX, FUTURE_AT, HORIZON
from idm import load as load_idm
from idm import small
from sim import suite


def now_batch(hists):
    agent = np.stack([small(h[-1]["agent"][None])[0] for h in hists])
    wrist = np.stack([small(h[-1]["wrist"][None])[0] for h in hists])
    state = np.stack([h[-1]["state"] for h in hists])
    return agent, wrist, state


def to_chunks(a):
    a = a.float().cpu().numpy()
    a[..., 6] = np.where(a[..., 6] >= 0, 1.0, -1.0)
    return list(a)


class BCPolicy:
    def __init__(self, idm_path):
        self.net, self.tasks = load_idm(idm_path)
        self.lang = [t.language for t in (suite().get_task(i) for i in range(10))]

    @torch.no_grad()
    def plan(self, hists, jobs):
        agent, wrist, state = now_batch(hists)
        imgs = torch.from_numpy(np.stack([agent, wrist], 1)).permute(0, 1, 4, 2, 3).cuda()
        task = torch.tensor([self.tasks.index(self.lang[j[0]]) for j in jobs]).cuda()
        a = self.net.unnorm(self.net(imgs, torch.from_numpy(state).cuda(), task))
        return to_chunks(a)


class VideoPolicy:
    """Predict the next 16 frames with the video model, read actions off them with the IDM."""

    def __init__(self, video_run, idm_path, steps=12, keep=0, cfg=1.0):
        from train_video import load_trained
        self.vae = ltx.load_vae()
        self.tr = load_trained(video_run)
        self.net, _ = load_idm(idm_path)
        from train_video import load_emb
        self.emb, self.cfg = load_emb(), cfg
        self.lang = [t.language for t in (suite().get_task(i) for i in range(10))]
        self.steps = steps
        self.gen = torch.Generator(device="cuda").manual_seed(0)
        self.keep, self.kept = keep, []           # keep a few predictions for figures

    @torch.no_grad()
    def plan(self, hists, jobs, mb=16):
        out = []
        for s in range(0, len(hists), mb):
            out += self._plan(hists[s:s + mb], jobs[s:s + mb])
        return out

    def _plan(self, hists, jobs):
        ctx = []
        for h in hists:
            fr = [o["agent"] for o in h[-CTX:]]
            fr = [fr[0]] * (CTX - len(fr)) + fr
            ctx.append(np.stack(fr))
        ctx = torch.from_numpy(np.stack(ctx)).cuda()
        prompts = [self.lang[j[0]] for j in jobs]
        te = torch.stack([self.emb[p][0] for p in prompts]).cuda()
        tm = torch.stack([self.emb[p][1] for p in prompts]).cuda()
        fut = ltx.predict(self.vae, self.tr, ctx, te, tm, steps=self.steps, gen=self.gen,
                          cfg=self.cfg, null=self.emb[""])  # (B,16,512,512,3)
        sel = fut[:, [d - 1 for d in FUTURE_AT]]
        b = sel.shape[0]
        sel = torch.nn.functional.interpolate(
            sel.flatten(0, 1).permute(0, 3, 1, 2).float(), size=(128, 128), mode="bilinear",
            antialias=True).round().clamp(0, 255).byte().view(b, len(FUTURE_AT), 3, 128, 128)
        agent, wrist, state = now_batch(hists)
        now = torch.from_numpy(np.stack([agent, wrist], 1)).permute(0, 1, 4, 2, 3).cuda()
        imgs = torch.cat([now, sel], 1)
        a = self.net.unnorm(self.net(imgs, torch.from_numpy(state).cuda()))
        if len(self.kept) < self.keep:
            self.kept.append(dict(ctx=ctx[0].cpu().numpy(), pred=fut[0, :, ::2, ::2].cpu().numpy(),
                                  job=jobs[0], t=len(hists[0])))
        return to_chunks(a)


class HybridPolicy:
    """BC for the first `bc_steps` steps of an episode, then the video policy. Tests whether the video
    policy's failures come from the start of the episode, where only the instruction says which way to go."""

    def __init__(self, bc, video, bc_steps=16):
        self.bc, self.video, self.k = bc, video, bc_steps

    def plan(self, hists, jobs):
        early = [i for i, h in enumerate(hists) if len(h) <= self.k]
        late = [i for i in range(len(hists)) if i not in early]
        out = [None] * len(hists)
        for idx, pol in ((early, self.bc), (late, self.video)):
            if idx:
                for i, c in zip(idx, pol.plan([hists[i] for i in idx], [jobs[i] for i in idx])):
                    out[i] = c
        return out


class SmolVLAPolicy:
    """A lerobot SmolVLA checkpoint driven through the same simulator harness and episodes."""

    def __init__(self, path):
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy as P
        self.pol = P.from_pretrained(path).cuda().eval()
        self.pre, self.post = make_pre_post_processors(self.pol.config, pretrained_path=path)
        self.lang = [t.language for t in (suite().get_task(i) for i in range(10))]

    @torch.no_grad()
    def plan(self, hists, jobs):
        img = lambda k: torch.from_numpy(np.stack([h[-1][k] for h in hists])).permute(0, 3, 1, 2).float() / 255
        batch = {"observation.images.image": img("agent"), "observation.images.image2": img("wrist"),
                 "observation.state": torch.from_numpy(np.stack([h[-1]["state"] for h in hists])),
                 "task": [self.lang[j[0]] for j in jobs]}
        self.pol.reset()
        a = self.post(self.pol.predict_action_chunk(self.pre(batch)))
        return to_chunks(a)


def ltx_data():
    from common import DATA
    return DATA
