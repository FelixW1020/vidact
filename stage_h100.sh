#!/bin/bash
# H100: latents for targets and pool, text embeddings, then the video models with a pool.
cd ~/vidact && source env.sh
while tmux has-session -t prep 2>/dev/null || tmux has-session -t ltxdl 2>/dev/null; do sleep 30; done
python cache_latents.py goal > latgoal.log 2>&1
python cache_latents.py text > text.log 2>&1
python cache_latents.py pool > latpool.log 2>&1
for k in 72 18 36 9; do
  python train_video.py --demos 10 --pool $k > /ephemeral/vidact_runs/video_d10_p$k.log 2>&1
done
