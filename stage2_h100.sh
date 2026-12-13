#!/bin/bash
# Replaces the training loop of stage_h100.sh: the pool sweep runs at 3 demos per task, where the
# BC control leaves room (64.5% vs 84.5% at 10 demos).
cd ~/vidact && source env.sh
until [ -f /ephemeral/vidact_data/lat_pool_meta.npz ]; do sleep 10; done
tmux kill-session -t stage 2>/dev/null; sleep 5; pkill -f train_video.py; sleep 5
for run in "3 72" "3 0" "3 18" "10 72" "3 36" "3 9"; do
  set -- $run
  python train_video.py --demos $1 --pool $2 > /ephemeral/vidact_runs/video_d$1_p$2.log 2>&1
done
