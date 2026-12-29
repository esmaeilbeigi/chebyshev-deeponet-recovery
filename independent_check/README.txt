Independent checks for Section 8.7

Heat_Equation_Notes.tex is the editable source of the notes (pdfLaTeX).
abstract.tex contains the proposed abstract only. It can be used without the
two suggested extensions to Proposition 8.1.

To repeat the deterministic calculations, install NumPy and SciPy and run

    python check_heat.py

The test environment used Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0.
The script writes five CSV files beside the script, replacing the supplied
tables. To limit BLAS parallelism, set OPENBLAS_NUM_THREADS=2 if appropriate.

The default calculation uses 2,200 Gauss-Legendre nodes and an output grid
of 2,001 Chebyshev-Lobatto points. The sine coefficients for the three initial
profiles are evaluated with x = +/-z^2 on the two halves. Positive time errors
use 600 sine modes. The noise calculation uses up to 2,000 modes and includes
a second calculation at tau = 1e-5 with only 600 modes. Exponentially suppressed
modes are omitted once their damping factor is below exp(-46).

table5.csv contains the 16 deterministic encoding errors after normalisation.
errors.csv uses the original input scaling of Figure 6.
slopes.csv uses a regression in log(N) for N = 65, 129 and 257.
noise.csv uses selected times including the additional points s = 2.5. The
column G_t_one is a grid estimate of the time-dependent lower bound.
profiles.csv compares the scaled signed errors with the proposed asymptotic
profiles in the last part of the notes. Values at short times and small
sensor counts need not be close to the fixed-time limit.

The refined directory contains a second check with 2,600 quadrature nodes,
8,001 output points and up to 2,100 modes. To reproduce it in a separate
directory, copy check_heat.py there, change into that directory and run

    python -c "from check_heat import run; run(2600,8001,2100)"

All reported suprema use finite grids. The script does not use or reproduce
the authors' neural training code and makes no claim about individual seeds.
The tables are independent checks for the authors, separate from the original
experiment records needed for the submission.
