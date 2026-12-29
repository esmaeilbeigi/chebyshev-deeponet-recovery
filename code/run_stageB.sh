#!/bin/bash
# Runs the whole Stage B grid (24 main runs + 8 ablation runs); resumable: configurations already present in
# results/stageB/stageB_runs.jsonl are skipped. Expected run time on one CPU core: about 25 minutes.
# Optional environment variable: STEPS (default 20000 Adam steps).
set -e
cd "$(dirname "$0")"
OUT=../results/stageB; mkdir -p $OUT; export STEPS=${STEPS:-20000}
for skip in 0 1; do
 for t in 0.01 0.001; do for N in 17 33; do for enc in interp vp; do for seed in 0 1 2; do
  if [ "$skip" = "1" ] && [ $seed -gt 0 ]; then continue; fi
  tag="\"t\": $t, \"N\": $N, \"enc\": \"$enc\", \"seed\": $seed, \"skip\": $skip"
  if grep -qF "$tag" $OUT/stageB_runs.jsonl 2>/dev/null; then continue; fi
  extra=""; [ "$skip" = "1" ] && extra="skip"
  python3 heat_stageB.py $OUT $t $N $enc $seed $extra > /dev/null
 done; done; done; done
done
echo "Stage B finished: $(wc -l < $OUT/stageB_runs.jsonl) runs in $OUT/stageB_runs.jsonl"
