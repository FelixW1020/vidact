#!/bin/bash
# After the goal latents and the pool conversion finish: text embeddings, then pool latents and the
# first video model (target demos only) side by side.
cd ~/vidact && source env.sh
while tmux has-session -t latgoal 2>/dev/null || tmux has-session -t prep 2>/dev/null; do sleep 30; done
python cache_latents.py text > text.log 2>&1
tmux new -d -s latpool "bash -c 'source env.sh; python cache_latents.py pool > latpool.log 2>&1'"
python train_video.py --demos 10 --pool 0 > /ephemeral/vidact_runs/video_d10_p0.log 2>&1
