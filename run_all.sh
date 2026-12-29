#!/bin/bash
# Reproduces all results and figures of Section 8.7 from scratch (about 35 minutes on one CPU core).
# Results are written to results/ and figures/ (existing files are overwritten).
set -e
cd "$(dirname "$0")/code"
python3 heat_stageA.py              # exact operator: encoding errors, noise amplification at the test times  (~20 s)
python3 heat_figs.py                # Figure E8 and Figure E9 (+ noise_amplification.csv)                    (~40 s)
bash run_stageB.sh                  # trained DeepONets: 24 main runs + 8 ablation runs                      (~30 min)
python3 check_theory.py      > ../results/verification/check_theory.log
python3 verify_kernel_noise.py > ../results/verification/verify_kernel_noise.log
python3 verify_limit.py      > ../results/verification/verify_limit.log
# Sections 8.1 to 8.6 (exact experiments and E7; add --full for the trained networks, about 1 more hour)
bash run_sections_8_1_to_8_6.sh
# Independent re-computation (separate code, writes its CSV files next to the script)
cd ../independent_check && python3 check_heat.py
