#!/bin/bash
# Run on the laptop: wait until a GPU machine's job chain writes its DONE marker, then pull results and
# checkpoints, push results to GitHub, and delete the machine (Hyperstack instances cannot be stopped).
#   nohup ./finalize.sh rhoda-va AUTO_VA_DONE > finalize_va.log 2>&1 &
set -u
export PATH=$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH
host=$1 marker=$2
R=/ephemeral/vidact_runs
CK=$HOME/vidact_ckpt/$host
cd "$(dirname "$0")"
log() { echo "[$(date -u +%H:%M:%S)] $*"; }

until ssh -o ConnectTimeout=20 $host "test -f $R/$marker" 2>/dev/null; do sleep 300; done
log "$host finished: $(ssh $host cat $R/$marker 2>/dev/null)"

# checkpoints worth keeping (no optimizer state, no data)
mkdir -p "$CK"
ssh $host "cd $R && tar chf - \$(ls -d video_*/best.pt video_*/log.json idm_*/best.pt bc_*/best.pt \
    smolvla_*/checkpoints/last/pretrained_model eval/*/predictions.npz *.log 2>/dev/null)" 2>/dev/null | tar xf - -C "$CK"
n=$(find "$CK" -name best.pt | wc -l | tr -d ' ')
log "copied $(du -sh "$CK" | cut -f1) to $CK ($n best.pt files)"

./sync_results.sh
rm -rf results/eval/smolvla_smoke results/diag/*_steps24/grid_*
uv run -q --with matplotlib --with numpy python make_figures.py > /dev/null
git add -A results figures
git commit -q -m "Results from $host (job chain finished $(date -u +%d\ %b\ %H:%M) UTC)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && git push -q && log "pushed $(git log --oneline | head -1)"

# delete only if the results and checkpoints made it to the laptop
if [ "$n" -gt 0 ] && [ -n "$(ls results/eval 2>/dev/null)" ]; then
  log "deleting $host"
  brev delete $host && log "deleted $host"
else
  log "NOT deleting $host: copy looks incomplete"
fi
