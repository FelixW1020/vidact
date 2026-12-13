#!/bin/bash
# Pull small result files (evaluations, diagnostics, training curves) from the Brev machines into results/.
# Checkpoints and data stay off git.
set -u
cd "$(dirname "$0")"
R=/ephemeral/vidact_runs
for host in rhoda-va rhoda-h100; do
  ssh -o ConnectTimeout=10 $host "cd $R 2>/dev/null && tar cf - --ignore-failed-read \
      \$(ls -d eval/*/results.json diag/*/diag.json diag/*/grid_00[0-9].png diag/*/grid_01[0-2].png prompt/*/prompt_test.json probe/*/probe.json \
             */log.json 2>/dev/null)" 2>/dev/null | tar xf - -C results 2>/dev/null || echo "skip $host"
done
# training curves go under results/train/<run>.json
mkdir -p results/train
for d in results/*/; do
  n=$(basename "$d"); [ -f "$d/log.json" ] && mv "$d/log.json" "results/train/$n.json" && rmdir "$d" 2>/dev/null
done
find results -name results.json -size +2M -print
