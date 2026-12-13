"""LTX VAE on LIBERO clips: reconstruction quality at 256 vs 512, and causality of the encoder."""
import numpy as np
import torch
import common
import ltx
from common import DATA

if __name__ == "__main__":
    vae = ltx.load_vae()
    eps = sorted((DATA / "goal").glob("ep_*.npz"))[:8]
    clips = []
    for e in eps:
        a = np.load(e)["agent"]
        t = len(a) // 2
        clips.append(a[t - 8: t + 17])
    x = torch.from_numpy(np.stack(clips)).cuda()
    for res in (256, 512):
        ltx.VID_RES = res
        z = ltx.encode(vae, x)
        rec = ltx.decode(vae, z).float()
        if res != 256:
            rec = torch.nn.functional.interpolate(rec.flatten(0, 1).permute(0, 3, 1, 2), size=(256, 256),
                                                  mode="bilinear", antialias=True).permute(0, 2, 3, 1).view(x.shape)
        mse = ((rec - x.float()) ** 2).mean(dim=(2, 3, 4))
        psnr = 10 * torch.log10(255 ** 2 / mse)
        print(f"res {res}: latent {tuple(z.shape)}  PSNR all {psnr.mean():.2f}  future frames {psnr[:, 9:].mean():.2f}")
        zc = ltx.encode(vae, x[:, :9])
        print(f"   causal check: |z(ctx alone) - z(full)[:2]| = {(zc - z[:, :, :2]).abs().max().item():.4f} (latent std {z.std().item():.2f})")
        if res == 512:
            import PIL.Image as I
            row = torch.cat([x[0, 12], rec[0, 12].round().clamp(0, 255).byte(), x[1, 20], rec[1, 20].round().clamp(0, 255).byte()], 1)
            I.fromarray(row.cpu().numpy()).save("/tmp/vae.png")
