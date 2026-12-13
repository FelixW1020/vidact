#!/bin/bash
# Episode-start fix for the 10-demo video model (pool size = $1, default 0): oversample start clips + text dropout,
# pick the guidance scale on held-out demos (prompt_test), then run the 200-episode closed loop.
cd ~/vidact && source env.sh
R=/ephemeral/vidact_runs
POOL=${1:-0}
V=$R/video_d10_p${POOL}_fix
python train_video.py --demos 10 --pool $POOL --start_frac 0.25 --text_drop 0.1 --out $V > $R/train_video_d10_p${POOL}_fix.log 2>&1
for c in 1 2 4; do
  python prompt_test.py --video $V --idm $R/idm_d10_s0/best.pt --demos 10 --cfg $c --times 0,8,16 \
      --out $R/prompt/d10_p${POOL}_fix_cfg$c > $R/prompt_fix_p${POOL}_cfg$c.log 2>&1
done
CFG=$(python3 -c "
import json
r={c: json.load(open(f'$R/prompt/d10_p${POOL}_fix_cfg{c}/prompt_test.json')) for c in (1,2,4)}
m={c: sum(v['err_true_prompt'] for v in r[c].values())/len(r[c]) for c in r}
print(min(m, key=m.get))")
echo "chosen cfg $CFG" > $R/fix_cfg_p${POOL}.txt
python eval.py video --idm $R/idm_d10_s0/best.pt --video $V --cfg $CFG --envs 20 --keep 8 \
    --out $R/eval/va_d10_p${POOL}_fix > $R/eval_va_d10_p${POOL}_fix.log 2>&1
