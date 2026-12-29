# Supplementary material for
*Chebyshev Sampling and Recovery for DeepONets on Continuous Inputs*

This package contains the code, the unrounded results and the figure files behind all numerical results of the manuscript:
Sections 8.1 to 8.6 (Figures 1 to 5, Tables 1 to 4, the exact experiments of Proposition on balls) and Section 8.7 (heat equation: Figures 6 and 7, Table 5, Propositions 8.1 to 8.3 and the numerical statements around them).
The figure and table numbers are those of the compiled manuscript; check them after the final compilation.

| Manuscript item | Experiment | Code | Stored results |
|---|---|---|---|
| Fig. 1 (norms, noise) | E1, E5 | `exp_exact.py` | `results_exact.json` |
| Fig. 2 (worst-case inputs) | E2a (exact), E2b (trained) | `exp_exact.py`, `exp_trained.py` | `results_exact.json`, `results_E2b.json` |
| Table 2 | E2b, 3 seeds + ablation | `exp_trained.py` | `results_E2b.json` |
| Table 3, Fig. 3 (error decomposition) | E3, 3 seeds | `exp_decomp.py` | `results_E3.json` |
| Fig. 4 (rates) | E4 | `exp_exact.py` | `results_exact.json` (`E4`, `E4_equalN`) |
| Proposition 6.13 (no uniform convergence on balls) | E6 | `exp_exact.py` | `results_exact.json` (`E6`) |
| Table 1 (standard DeepONet, trained trunk) | three seeds (0, 1, 2), L-BFGS polish | `mlp_trunk.py`, `drive.py` | `res_main.jsonl` |
| Table 4, Fig. 5 (equal sensors, integral operator) | E7 | `exp_equal_sensors.py` (reconstructed, see below) | `results_E7.json` |
| Fig. 6, Fig. 7, Table 5, Props. 8.1 to 8.3 | Section 8.7 | `heat_*.py`, `verify_*.py` | `results/stageA`, `stageB`, `noise`, `verification` |

## Layout
```
code/sections_8_1_to_8_6/      scripts of Sections 8.1 to 8.6 (E0 to E7, Table 1); see the table above and `README_original.txt`
  core.py, donet.py           interpolation and de la Vallee-Poussin encoders; NumPy DeepONets (manual back-propagation, Adam)
  tools/build_tex.py          typesetting helper of the authors (not needed for any number)
code/run_sections_8_1_to_8_6.sh  re-runs E0 to E7 (about 1 minute) or, with `--full`, also the trained networks (about 1 hour)
code/                         scripts of Section 8.7
  heat_stageA.py              exact heat operator: encoding errors, noise amplification (data of Fig. 6)
  heat_figs.py                Figure 6 (E8_heat_encoding.pdf) and Figure 7 (E9_heat_noise.pdf)
  heat_stageB.py              one trained DeepONet run (Table 5)
  run_stageB.sh               the whole Stage B grid, resumable
  check_theory.py             Chebyshev coefficients of the test profiles, alias coefficients e_j, bound (k+1)
  verify_kernel_noise.py      numerical checks for Lemma A.1 and Proposition 8.3
  verify_limit.py             numerical checks for Lemma A.3 and Proposition 8.2 (also even-N control)
results/
  sections_8_1_to_8_6/                results_exact.json, results_E2b.json, results_E3.json, res_main.jsonl, results_E7.json, E7_check.txt
  stageA/heat_stageA_results.csv    unrounded encoding errors and noise amplification (225 rows)
  stageA/selftests.log              self-tests of the encoders and of the quadrature
  stageB/stageB_runs.jsonl          one line per training run (32 runs), unrounded
  stageB/stageB_summary.csv         means over seeds for all three test inputs
  noise/noise_amplification.csv     Lambda_N(t) on the grid used for Figure 7
  noise/noise_collapse.json         the same data as json
  verification/*.log, stage2_report.md   outputs of the verification scripts
figures/                      the figure files of the manuscript (E1 to E5, E7, E8, E9)
independent_check/            independent re-computation by a co-author (check_heat.py, his README and CSV files)
run_all.sh, requirements.txt, environment.txt, MANIFEST.sha256
```

## How to run
Python 3, NumPy, SciPy and Matplotlib (`pip install -r requirements.txt`). `./run_all.sh` reproduces Section 8.7
(about 35 minutes on one core, dominated by the 32 training runs); `code/run_sections_8_1_to_8_6.sh [--full]` does the same for Sections 8.1 to 8.6. The scripts use paths relative to the package.
Stage A and the figures take under one minute and can be run separately:
`python3 code/heat_stageA.py; python3 code/heat_figs.py`.
One training run: `cd code; STEPS=20000 python3 heat_stageB.py ../results/stageB 0.01 17 vp 0` (arguments: output directory, t, N, recovery `interp|vp`, seed, optional `skip`).
Environment variables: `HEAT_OUT` (Stage A output directory), `STEPS` (Adam steps, default 20000).

## Parameters (exact values)
**Operator.** Dirichlet heat equation on (-1,1), kappa = 1; eigenfunctions phi_k(x) = sin(k pi (x+1)/2), lambda_k = (k pi/2)^2, orthonormal in L^2(-1,1).
**Recoveries.** `interp`: interpolation at N Chebyshev points of the first kind (n = N-1). `f15`: filter E_{n,m} with m = N-1, n = floor(2m/3).
`vp`: filter with m = 2n, N = 2n+1. All N are odd. Cardinal functions are evaluated from closed Chebyshev formulas (no barycentric evaluation).
**Stage A (Figure 6, data of Section 8.7).** Sensors N in {17, 33, 65, 129, 257}; times t in {0, 1e-4, 1e-3, 1e-2, 1e-1}; test inputs u0 = (1-x^2) v, v = 1/(1+25x^2) (`runge`), |x|^{3/2} (`abs32`), |x| (`abs1`), in their original scaling.
600 sine modes (the multiplier of mode 600 is below 3e-39 at t = 1e-4); Gauss-Legendre with 2500 nodes on [-1,1] for polynomial data; for u0 on each half interval after x = s^3, 4000 Gauss-Legendre nodes;
output grid: 2001 Chebyshev-Lobatto points cos(pi j/2000). At t = 0 the error is evaluated directly (G_0 = Id). `err_int` is the maximum over |x| <= 1/2.
Noise: worst-case amplification = max over the output grid of the exact row sum, sum_i |(G_t l_i)(x)|; random-sign amplification = mean over 200 draws; realised errors for delta in {1e-6, 1e-3}.
Self-tests (`selftests.log`): polynomial reproduction, ||E|| = 3/2 for the filter with m = 2n, quadrature of eigenmodes, truncation level.
**Noise figure (Figure 7).** Times: 17 values of `numpy.logspace(-5, -1, 17)`; 1500 sine modes, 4000 Gauss-Legendre nodes, 4001 output points cos(pi j/4000).
**Stage B (Table 5).** Times {1e-3, 1e-2}; N in {17, 33}; recoveries `interp`, `vp`; seeds 0, 1, 2 (main grid, 24 runs); ablation with a linear skip connection, seed 0 only (8 runs, `skip` = 1).
Trunk: sine basis phi_1..phi_q with q = 94 (t = 1e-3) and q = 31 (t = 1e-2) (exp(-lambda_q t) < 1e-9). Branch: tanh MLP, two hidden layers of width 128, Glorot-type initialisation (output layer scaled by 0.5), no skip connection in the main grid.
Loss: batch mean of the sum of squared coefficient errors (= ||F - P_q G_t(R a)||^2 in L^2(-1,1)). Adam (beta = 0.9, 0.999), 20000 steps, batch 256, learning rate 2e-3 decaying exponentially to 1e-5.
Training pool: 6000 training and 2000 held-out functions, each scaled to unit sup-norm on the output grid: with probability 1/2 a random Chebyshev series (41 terms, coefficients ~ N(0,1)(1+k)^{-s}, s ~ U[1.5, 4]), otherwise +-|x-c|^p with p in {1, 3/2, 2}, c = 0 with probability 0.3 and c ~ U[-1/2, 1/2] otherwise. Test inputs are scaled to unit sup-norm.
`eps_box` is the maximum over the 2000 held-out sample vectors of the sup-norm network error. Per input: `enc_*` (encoding error), `net_*` (network error), `tot_*` (total error).

## Parameters of Sections 8.1 to 8.6
**Exact experiments** (`exp_exact.py`, no training, double precision): output grid cos(pi j/20000) (20001 points); E4 also uses extended precision (long double) for the VP recovery of the analytic input; E5 averages 200 random-sign draws.
**E2b** (`exp_trained.py`): identity operator, interpolatory (n+1 nodes) and VP (2n+1 nodes) recoveries, n in {4, 8, 16, 32}; DeepONet with fixed Chebyshev trunk (q = 2n+1) and trained branch (linear skip + tanh MLP, two hidden layers of width 64); Adam, 20000 steps, batch 128, 48 random y-points per step, learning rate 3e-3 decaying exponentially to 2%; training inputs: one third uniform in the box [-1,1]^N, one third vertices of the box, one third samples of kinked functions; seeds 0, 1, 2 (`default_rng(1000*seed+n)`), no-skip ablation with seed 0; `eps_box` = maximum over 2000 held-out draws (rng 999) on 4001 output points.
**E3** (`exp_decomp.py`): operator G(u)(y) = int_{-1}^y u^2, VP recovery; Chebyshev-trunk DeepONet with q = 4n+1 and tanh branch of width 128 with skip; pool of 6000 inputs (half random Chebyshev series with coefficients ~ (1+k)^(-s), s in [1.5,4]; half +-|x-c|^p, p in [1,3], |c| <= 0.8); batch 128; n <= 16: learning rate 2e-3, 15000 steps; n = 32: 1e-3, 25000 steps; training y-points max(97, 2(4n+1)); quadrature with 2n+6 Gauss-Legendre points; seeds 0, 1, 2 (`default_rng(100*seed+n)`); test grid 1201 points.
**Table 1** (`mlp_trunk.py`, `drive.py`): standard DeepONet with trained tanh-MLP trunk and branch (two hidden layers of width 128, q = 2n+1), identity operator; Adam 15000 steps (1000 warm-up steps, cosine decay to 2% of lr0 = 2e-3), batch 128, 48 y-points; followed by full-batch L-BFGS-B (2500 iterations) on 2500 inputs and max(129, 4n+3) y-points; seeds 0, 1, 2 (`default_rng(1000*seed+n)`); evaluation on 4001 points. The `secs` entries of `res_main.jsonl` are wall-clock times on the original machine.
**E7** (`exp_equal_sensors.py`): N in {17, 33, 65, 129}; interpolation; filter with m = N-1, n = floor(2m/3); filter with m = 2n; G(Eu) by Gauss-Legendre quadrature with deg(Eu)+6 points on [-1,y], G(u) exact; 1201 output points.

## Seeds and determinism
Stage A: `numpy.random.default_rng(0)` (module level in `heat_stageA.py`; used for the polynomials of the self-tests and for the random-sign draws, so the output depends on the loop order, which is fixed).
Stage B: seed `s` uses `numpy.random.default_rng(1000 + s)` for the training pool, the weight initialisation and the mini-batches.
Re-running from a clean copy on one core (Python 3.12.3, NumPy 2.5.4) reproduced the stored Stage A table, the noise-amplification data and a stored training run of Section 8.7 (t = 1e-2, N = 17, `vp`, seed 0) **bit for bit** (relative difference 0.0). The same holds for Sections 8.1 to 8.6: all 494 numbers of `results_exact.json`; the E2b runs n = 4 (interpolation and VP, seed 0, all reported quantities); the E3 run n = 2, seed 0 (three inputs, four quantities each); and the Table 1 run n = 4 (interpolation, seed 0; including the Adam stage before the L-BFGS polish). The 24 records of Table 1 (`res_main.jsonl`, seeds 0, 1, 2) and the 32 training runs of Section 8.7 were repeated independently by a co-author (Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, one BLAS thread per worker). The heat-equation records were reproduced exactly; the Table 1 records in this deposit are those of that repetition, and their seed-0 records coincide with the eight seed-0 records of the first author (Python 3.12.3, NumPy 2.5.4) in all metrics. The networks of Tables 2 and 3 were checked by aggregation: all 32 entries of Table 2 and all 45 entries of Table 3 agree with the stored records at the printed precision. With other library versions or thread counts the last digits of trained runs can differ.
With several BLAS threads or other library versions the last digits of the training runs can differ; the conclusions do not depend on them.

## Checks performed (see `results/verification/` and `stage2_report.md`)
* Stage A self-tests: ||E|| = 1.5 to 5e-14 for the filter with m = 2n; polynomial reproduction to 1.1e-11; quadrature checks to 5e-13.
* Lemma A.1 (kernel sums): max_x sum_j |M_j(x)| times sqrt(t) is 0.57 to 0.69 for t from 1e-4 to 1e-1.
* Proposition 8.3: the formula for the evolved cardinal functions agrees with the direct computation to 3.3e-16; the two-sided bound holds in all 24 tested cases.
* Lemma A.3 / Proposition 8.2: a_j j^beta / T_j(0) approaches -B_alpha to five digits; relative sup-difference between the scaled error profile and the limit at t = 1e-2: 4.0e-4 (interpolation) and 8.2e-3 (filters) for alpha = 1, N = 257; for even N the limit is multiplied by 1 - 2^{1-beta} (observed 0.50 for alpha = 1).
* Independent re-computation (`independent_check/`, code written separately by a co-author): 16 of 16 encoding errors of Table 5 reproduced to the printed precision; slopes and noise amplification as in the manuscript. Re-running his script here gave the same CSV files (Table 5 values to 3e-12, slopes 7e-12, noise 6e-16, profiles 2e-7; the error table differs by at most 1.2e-7 relative for values above 1e-10, and at the 1e-14 rounding level below).
All suprema are maxima over finite grids and therefore numerical estimates, not certificates.

## Column dictionaries
`heat_stageA_results.csv`: `N`, `enc` (interp, f15, vp), `n`, `m`, `t`, `u0` (runge, abs32, abs1), `err_full` (sup over [-1,1]), `err_int` (sup over |x| <= 1/2), `amp_adv` / `amp_adv_int` (worst-case amplification over [-1,1] / |x| <= 1/2), `amp_rnd` / `amp_rnd_int` (random-sign), `lebesgue` (norm of the recovery), `err_adv_<delta>`, `err_rnd_<delta>` (realised sup error with sensor noise of size delta; adversarial / random).
`stageB_runs.jsonl`: `t`, `N`, `enc`, `seed`, `skip`, `q`, `eps_box`, `train_mse`, `secs`, and `enc_/net_/tot_` + `runge|abs32|abs1`.
`noise_amplification.csv`: `N`, `recovery`, `t`, `s = sqrt(kappa t) N`, `Lambda_N(t)`.

## Suggested data availability statement
"The code, the unrounded numerical results and the figure files of Section 8.7 are available at (https://github.com/esmaeilbeigi/chebyshev-deeponet-recovery/tree/main). The package includes an independent re-computation of the deterministic quantities and instructions to reproduce all results."

## Notes and items to be completed by the authors before deposit
* `exp_equal_sensors.py` (E7, Table 4 and Figure 5) was **reconstructed** while preparing this package from the description in Section 8.6, because the original script was not among the files available; it uses the encoders of `core.py` and the filter of Proposition 2.5, and reproduces 35 of the 36 published table entries to the printed two digits and the remaining one (7.4e-14 against 7.5e-14, rounding level) to 1.4%; maximum relative difference over all entries 4.0% (`results/sections_8_1_to_8_6/E7_check.txt`). If the original script exists, replace it and re-run the comparison. Figure 5 in `figures/` is the original file of the authors, not the output of this script.
* The figure files in `figures/` for E1 to E5 and E7 are the authors' original files; the scripts regenerate the figures of the same name (`figs/`), not byte-identical PDFs.
* The repository DOI, to be added to this README and to the Data availability statement of the article once it has been minted (see CITATION.cff).
* Re-run `run_all.sh` on the final machine and update `environment.txt` and `MANIFEST.sha256` (`sha256sum` of every file).

## Licence and citation
Code and data are released under the MIT licence (file `LICENSE`). Please cite the article and this repository (`CITATION.cff`). The directory `independent_check/` contains the independent re-computation written by a co-author.
