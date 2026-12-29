Reproduction of the computational illustrations (Python 3, NumPy, SciPy, Matplotlib; no deep-learning framework needed).
  python exp_exact.py                 # E0 (checks), E1, E2a, E4, E5, E6  (exact, ~1 min)
  python exp_trained.py 3 20000       # E2b: trained DeepONets, identity operator, 3 seeds + no-skip ablation (~30 min on one CPU core)
  python exp_decomp.py 2,4,8,16,32 3 E3   # E3: error decomposition, 3 seeds (~15 min)
  python build_tex.py                 # fills exp_template.tex from the JSON results and writes main_new.tex
Figures are written to figs/ (created automatically). core.py contains the interpolation and de la Vallee-Poussin encoders.
Hyper-parameters of E3: n<=16: lr 2e-3, 15000 steps; n=32: lr 1e-3, 25000 steps; training points max(97, 2(4n+1)).
