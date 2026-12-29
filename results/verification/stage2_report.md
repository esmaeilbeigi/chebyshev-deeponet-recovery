# Stage 2: independent check of the mathematics in Francesco's notes (Prop. 8.1 and extensions)

Scripts: `verify_a.py` (kernel sum, noise bound), `verify_b.py` (coefficient asymptotics, fixed-time limit, even-N control).
They reuse the encoders of `heat_stageA.py`; the coefficient check uses an independent DCT (2^21 nodes).
All suprema are over finite grids (2001 Chebyshev-Lobatto points).

## 1. Sharper bound: sum_j |M_j(x)| <= C delta^(-1/2), delta = min(1, tau)
max_x sum_j |M_j(x)|:   tau=1e-4: 56.91 | 1e-3: 18.33 | 1e-2: 6.118 | 1e-1: 2.167 | 1: 0.188
times sqrt(tau):         0.569 | 0.580 | 0.612 | 0.685 | 0.188     (log-log slope on [1e-4,1e-1]: -0.473)
Truncation: modes up to 1200, j up to 1500, tail |M_j| < 2e-9.

## 2. Noise: 0 <= Lambda_N(t) - ||G_t 1|| <= 4 sum_{j>n} sup_x |M_j|
- The formula W_i(x) = w_i (M_0 + 2 sum c_j M_j cos(j theta_i)) agrees with the directly computed evolved cardinal functions to 3.3e-16 (interpolation and m=2n, N=33, tau=0.01); sum_i W_i = G_t 1.
- Inequality satisfied in all 24 tested cases (tau = 0.01, 0.1; N = 17, 33, 65, 129; three recoveries); round-off level -9e-16 where the difference is zero.
- The bound is not sharp but scales like n^-3: interpolation, tau=0.01: 2.82e-3 (N=33), 3.61e-4 (N=65), 4.56e-5 (N=129).

## 3. Chebyshev coefficients of f_alpha = (1-x^2)|x|^alpha:  a_j j^beta / T_j(0) -> -B_alpha,  B_alpha = (4/pi) Gamma(alpha+1) sin(pi alpha/2)
alpha=1:   -B = -1.27324; ratios at j=50..1600: -1.27682 -1.27413 -1.27346 -1.27330 -1.27325 -1.27324
alpha=1.5: -B = -1.19683; ratios at j=50..1600: -1.20209 -1.19814 -1.19715 -1.19691 -1.19685 -1.19683
Odd coefficients vanish (<= 3e-17). This is Lemma 2.1(i) of H. Wang (SIAM J. Numer. Anal. 61 (2023) 952-972, arXiv:2106.03456) with xi=0, g=1-x^2 (Wang cites M. Kzaz, J. Comput. Appl. Math. 114 (2000) 217-230, Thm 2.1).

## 4. Fixed-time limit  N^beta [G_t(E f) - G_t f](x) -> -D_alpha K_tau(x,0),  D_alpha = 2^(1-alpha) Gamma(alpha+1) sin(pi alpha/2) zeta(alpha+1),  N odd
Predicted sup-norm (alpha=1): 14.6738 (tau=1e-3), 4.6403 (1e-2), 1.4673 (1e-1); ratios sqrt(10): the constant is proportional to tau^(-1/2).
Relative sup difference of the signed profiles, N = 65, 129, 257, 513, alpha=1, tau=0.01:
  interpolation: 6.3e-3, 1.6e-3, 4.0e-4, 1.0e-4   (O(N^-2))
  m~1.5n and m=2n: 3.8e-2, 1.7e-2, 8.2e-3, 4.0e-3   (O(N^-1), since m = N-1)
tau = 0.1: interpolation 9.8e-4 ... 1.6e-5; filters 3.3e-2 ... 3.9e-3.   tau = 1e-3 (sqrt(tau) N = 2 at N=65) is still pre-asymptotic: 6%-22% at N=65, 0.1%-0.7% at N=513.
alpha=1.5: same pattern (interpolation 1.1e-2 -> 1.8e-4 at tau=0.01; filters 5.1e-2 -> 5.1e-3).

Even-N control (interpolation, alpha=1, tau=0.01, N=64,...,512): N^2 sup-error -> 2.32, i.e. half of the odd-N value 4.64; the factor is (1 - 2^(1-beta)) = eta(beta)/zeta(beta), as predicted by the alternating aliasing signs. The hypothesis "N odd" (x=0 a sampling node) is therefore necessary for the stated constant.

## 5. Ratio err / (A n^-beta (1+tau^-p)) in the Stage A data (A = sup_j j^beta |a_j|; interpolation and m=2n)
Both forms are bounded in the data (ratios 0.00-0.19). The honest evidence of sharpness in tau is the leading constant in section 4, which is proportional to tau^(-1/2).
