"""LTX-Video 2B (0.9.5) as an action-free video predictor for LIBERO.

Clip layout (25 frames at the simulator's 20 Hz):
    frames t-8 .. t        context (9 frames)  -> latent frames 0, 1   (kept clean)
    frames t+1 .. t+16     future  (16 frames) -> latent frames 2, 3   (generated)

The VAE encoder is causal in time, so the context latents of a 25-frame clip equal the latents of
the 9 context frames alone, which is what the robot has at test time (checked in `check_vae`).
Context tokens get timestep 0 and future tokens the flow-matching timestep, the same per-token
conditioning LTX's own condition pipeline uses. The model is told the task in words (T5 prompt).
"""

import functools

import torch
import torch.nn.functional as F
from diffusers import AutoencoderKLLTXVideo, LTXVideoTransformer3DModel

from common import CTX, HORIZON, VID_RES

REPO = "Lightricks/LTX-Video-0.9.5"
FPS = 20.0
N_CTX_LAT = 2            # latent frames of context
N_LAT = 4                # latent frames per clip
DECODE_T, DECODE_NOISE = 0.05, 0.025


def load_vae(dev="cuda"):
    vae = AutoencoderKLLTXVideo.from_pretrained(REPO, subfolder="vae", torch_dtype=torch.bfloat16)
    return vae.to(dev).eval().requires_grad_(False)


def load_transformer(dev="cuda"):
    tr = LTXVideoTransformer3DModel.from_pretrained(REPO, subfolder="transformer",
                                                    torch_dtype=torch.bfloat16)
    return tr.to(dev)


@torch.no_grad()
def encode_text(prompts, dev="cuda", max_len=128):
    """T5 embeddings for a list of prompts -> {prompt: (emb (L, 4096) bf16, mask (L,) bool)}."""
    from transformers import T5EncoderModel, T5TokenizerFast
    tok = T5TokenizerFast.from_pretrained(REPO, subfolder="tokenizer")
    enc = T5EncoderModel.from_pretrained(REPO, subfolder="text_encoder",
                                         torch_dtype=torch.bfloat16).to(dev).eval()
    out = {}
    for p in prompts:
        t = tok([p], padding="max_length", max_length=max_len, truncation=True,
                add_special_tokens=True, return_tensors="pt")
        e = enc(t.input_ids.to(dev), attention_mask=t.attention_mask.to(dev))[0]
        out[p] = (e[0].cpu(), t.attention_mask[0].bool())
    del enc
    torch.cuda.empty_cache()
    return out


def to_vae_input(frames):
    """uint8 (B, F, H, W, 3) -> float (B, 3, F, VID_RES, VID_RES) in [-1, 1]."""
    x = frames.permute(0, 4, 1, 2, 3).float() / 127.5 - 1
    b, c, f, h, w = x.shape
    if h != VID_RES:
        x = x.transpose(1, 2).flatten(0, 1)
        x = F.interpolate(x, size=(VID_RES, VID_RES), mode="bicubic", align_corners=False)
        x = x.view(b, f, c, VID_RES, VID_RES).transpose(1, 2)
    return x.clamp(-1, 1)


def norm_lat(vae, z):
    m = vae.latents_mean.view(1, -1, 1, 1, 1).to(z)
    s = vae.latents_std.view(1, -1, 1, 1, 1).to(z)
    return (z - m) * vae.config.scaling_factor / s


def denorm_lat(vae, z):
    m = vae.latents_mean.view(1, -1, 1, 1, 1).to(z)
    s = vae.latents_std.view(1, -1, 1, 1, 1).to(z)
    return z * s / vae.config.scaling_factor + m


@torch.no_grad()
def encode(vae, frames):
    """uint8 (B, F, H, W, 3) on GPU -> normalized latents (B, 128, 1 + (F-1)/8, h, w) bf16."""
    x = to_vae_input(frames).to(torch.bfloat16)
    return norm_lat(vae, vae.encode(x).latent_dist.mode())


@torch.no_grad()
def decode(vae, z, gen=None):
    """normalized latents -> uint8 (B, F, VID_RES, VID_RES, 3)."""
    z = denorm_lat(vae, z.to(torch.bfloat16))
    noise = torch.randn(z.shape, generator=gen, device=z.device, dtype=z.dtype)
    z = (1 - DECODE_NOISE) * z + DECODE_NOISE * noise
    t = torch.full((z.shape[0],), DECODE_T, device=z.device, dtype=z.dtype)
    x = vae.decode(z, t, return_dict=False)[0]
    return ((x.float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 4, 1)


def pack(z):
    """(B, C, F, h, w) -> (B, F*h*w, C)."""
    return z.flatten(2).transpose(1, 2)


def unpack(x, f, h, w):
    return x.transpose(1, 2).reshape(x.shape[0], -1, f, h, w)


@functools.lru_cache(maxsize=8)
def video_coords(b, f, h, w, dev):
    """Pixel-space (t, y, x) coordinates of each latent token, as LTX's condition pipeline builds them."""
    g = torch.stack(torch.meshgrid(torch.arange(f, device=dev), torch.arange(h, device=dev),
                                   torch.arange(w, device=dev), indexing="ij"), 0)
    g = g.reshape(1, 3, -1).repeat(b, 1, 1).float()
    g = g * torch.tensor([8.0, 32.0, 32.0], device=dev)[None, :, None]
    g[:, 0] = (g[:, 0] + 1 - 8).clamp(min=0) / FPS
    return g


def ctx_mask(f, h, w, dev):
    """(f*h*w,) bool: True for context tokens."""
    m = torch.zeros(f, h * w, dtype=torch.bool, device=dev)
    m[:N_CTX_LAT] = True
    return m.flatten()


def model_out(tr, x, sigma_tok, text, text_mask, f, h, w):
    """Velocity prediction. x (B, S, C), sigma_tok (B, S) in [0, 1]."""
    return tr(hidden_states=x, encoder_hidden_states=text, timestep=sigma_tok * 1000,
              encoder_attention_mask=text_mask.to(x.dtype), video_coords=video_coords(
                  x.shape[0], f, h, w, x.device), return_dict=False)[0]


def flow_loss(tr, z, text, text_mask):
    """Flow-matching loss on the future latents of normalized clip latents z (B, C, 4, h, w)."""
    b, c, f, h, w = z.shape
    x0 = pack(z).float()
    cm = ctx_mask(f, h, w, z.device)[None]
    sigma = torch.sigmoid(torch.randn(b, 1, device=z.device))          # logit-normal
    noise = torch.randn_like(x0)
    xt = torch.where(cm[..., None], x0, (1 - sigma[..., None]) * x0 + sigma[..., None] * noise)
    st = torch.where(cm, torch.zeros_like(sigma), sigma.expand(b, cm.shape[1]))
    v = model_out(tr, xt.to(torch.bfloat16), st, text, text_mask, f, h, w).float()
    tgt = noise - x0
    fm = (~cm)[..., None].float()
    return (((v - tgt) ** 2) * fm).sum() / (fm.sum() * c * b)


@torch.no_grad()
def sample(tr, z_ctx, text, text_mask, h, w, steps=12, gen=None, cfg=1.0, null=None):
    """Generate the 2 future latent frames given normalized context latents (B, C, 2, h, w).
    cfg > 1 applies classifier-free guidance against the empty prompt null = (emb, mask)."""
    b, c = z_ctx.shape[:2]
    dev = z_ctx.device
    f = N_LAT
    cm = ctx_mask(f, h, w, dev)[None].expand(b, -1)
    x = torch.randn(b, c, f, h, w, generator=gen, device=dev)
    x[:, :, :N_CTX_LAT] = z_ctx.float()
    x = pack(x)
    sig = torch.linspace(1.0, 0.0, steps + 1, device=dev)
    for i in range(steps):
        st = torch.where(cm, 0.0, sig[i]).float()
        if cfg != 1.0:
            ne = null[0][None].expand(b, -1, -1).to(text)
            nm = null[1][None].expand(b, -1).to(text_mask)
            vv = model_out(tr, torch.cat([x, x]).to(torch.bfloat16), torch.cat([st, st]),
                           torch.cat([text, ne]), torch.cat([text_mask, nm]), f, h, w).float()
            vc, vu = vv[:b], vv[b:]
            v = vu + cfg * (vc - vu)
        else:
            v = model_out(tr, x.to(torch.bfloat16), st, text, text_mask, f, h, w).float()
        x_new = x + (sig[i + 1] - sig[i]) * v
        x = torch.where(cm[..., None], x, x_new)
    return unpack(x, f, h, w)


@torch.no_grad()
def predict(vae, tr, ctx_frames, text, text_mask, steps=12, gen=None, cfg=1.0, null=None):
    """uint8 context frames (B, 9, H, W, 3) on GPU -> uint8 predicted frames (B, 16, VID_RES, VID_RES, 3)."""
    assert ctx_frames.shape[1] == CTX
    z_ctx = encode(vae, ctx_frames)
    h, w = z_ctx.shape[-2:]
    z = sample(tr, z_ctx, text, text_mask, h, w, steps, gen, cfg, null)
    return decode(vae, z, gen)[:, CTX:CTX + HORIZON]
