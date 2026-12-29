#!/bin/bash
# Re-runs the experiments of Sections 8.1 to 8.6 and writes into results/sections_8_1_to_8_6/rerun (the stored results stay untouched).
#   ./run_sections_8_1_to_8_6.sh          exact experiments (E0, E1, E2a, E4, E5, E6, E7)                       (about 1 minute)
#   ./run_sections_8_1_to_8_6.sh --full   in addition the trained networks: E2b, E3 and Table 1                (runtime varies)
set -e
HERE="$(cd "$(dirname "$0")" && pwd)/sections_8_1_to_8_6"
OUT="$HERE/../../results/sections_8_1_to_8_6/rerun"; mkdir -p "$OUT"; cd "$OUT"
python3 "$HERE/exp_exact.py"  > exp_exact.log           # E0, E1, E2a, E4, E5, E6: results_exact.json, figs/E1, E2a, E4, E5
python3 "$HERE/exp_equal_sensors.py" > exp_E7.log       # E7: results_E7.json, figs/E7_equal_sensors.pdf (reconstructed script)
if [ "$1" = "--full" ]; then
  python3 "$HERE/exp_trained.py" 3 20000 > exp_trained.log          # E2b: results_E2b.json (3 seeds + no-skip ablation), about 30 min
  python3 "$HERE/exp_decomp.py" 2,4,8,16,32 3 E3 > exp_decomp.log   # E3: results_E3.json (3 seeds), about 15 min
  python3 "$HERE/drive.py" main 100000 > drive.log                  # Table 1: three seeds, trained trunk. Runtime varies.
fi
echo "done: results in $OUT"
