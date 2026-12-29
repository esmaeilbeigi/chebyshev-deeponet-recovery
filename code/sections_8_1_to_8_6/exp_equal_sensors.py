"""E7: output error ||G(Eu)-G(u)||_inf for G(u)(y)=int_{-1}^y u(t)^2 dt at an equal number N of sensors (Section 8.6, Table 4, Figure 5).
Interpolation at N Chebyshev points; filtered recovery E_{n,m} of Proposition 2.5 with m=N-1, n=floor(2m/3); filter with m=2n (N=2n+1).
G(Eu) is computed with Gauss-Legendre quadrature of deg(Eu)+6 points on [-1,y] (exact for the squared polynomial); G(u) is exact.
NOTE: this script was reconstructed during the preparation of the supplementary material from the description in Section 8.6
(the original script of Section 8.6 was not available); it reproduces all 36 entries of the published table to the printed precision
(see results/sections_8_1_to_8_6/E7_check.txt).   usage: python exp_equal_sensors.py
Writes results_E7.json and figs/E7_equal_sensors.pdf in the current directory."""
import os, json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from numpy.polynomial.legendre import leggauss
from core import *
os.makedirs("figs", exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150})

def filter_kernel(t, n, m):
    s = np.sin(t / 2.0); out = np.empty_like(t); small = np.abs(s) < 1e-12
    out[small] = float(m + n)                                   # limit t -> 0 of W_{n,m}
    out[~small] = np.sin((m + n) * t[~small] / 2) * np.sin((m - n) * t[~small] / 2) / ((m - n) * s[~small] ** 2)
    return out

def filter_cardinal_matrix(n, m, y):
    """E_{n,m} f = sum_k f(x_k) l_k, x_k = cos(pi k/m), k=0..m (Chebyshev-Lobatto points); W_{n,m} = (m K_{m-1} - n K_{n-1})/(m-n)."""
    th = np.arccos(np.clip(np.asarray(y, float), -1, 1)); N2 = 2 * m
    L = np.zeros((len(th), m + 1))
    for k in range(m + 1):
        thk = np.pi * k / m
        L[:, k] = (filter_kernel(th - thk, n, m) + (0 if k in (0, m) else filter_kernel(th + thk, n, m))) / N2
    return L

# sanity check: for m = 2n the filter is the VP encoder of core.py
_y = np.cos(np.linspace(0, np.pi, 301))
assert np.abs(filter_cardinal_matrix(8, 16, _y) - vp_cardinal_matrix(8, _y)).max() < 1e-12

F = lambda x: x / (2 * (1 + 25 * x ** 2)) + np.arctan(5 * x) / 10
tests = {"1/(1+25x^2)": (lambda x: 1 / (1 + 25 * x ** 2), lambda y: F(y) - F(-1.0)),
         "|x|^{3/2}": (lambda x: np.abs(x) ** 1.5, lambda y: (1 + np.sign(y) * np.abs(y) ** 4) / 4),
         "|x|": (lambda x: np.abs(x), lambda y: (y ** 3 + 1) / 3)}
Ytest = np.cos(np.linspace(0, np.pi, 1201))

def recoveries(N):
    m = N - 1; n_v = (N - 1) // 2
    return {"interp": (cheb1_nodes(N - 1), lambda y, n=N - 1: interp_cardinal_matrix(n, y), N - 1),
            "filter_1.5n": (np.cos(np.arange(m + 1) * np.pi / m), lambda y, n=(2 * m) // 3, m=m: filter_cardinal_matrix(n, m, y), m - 1),
            "filter_2n": (lobatto_nodes(n_v), lambda y, n=n_v: vp_cardinal_matrix(n, y), 2 * n_v - 1)}

def G_of_recovery(card, deg, a, y, chunk=200):
    s, w = leggauss(deg + 6); out = np.empty(len(y))
    for i in range(0, len(y), chunk):
        yy = y[i:i + chunk]
        t = -1 + (yy[:, None] + 1) * (s[None, :] + 1) / 2; W = (yy[:, None] + 1) / 2 * w[None, :]
        p = (card(t.ravel()) @ a).reshape(t.shape); out[i:i + chunk] = (p ** 2 * W).sum(1)
    return out

Ns = [17, 33, 65, 129]; res = []
for N in Ns:
    for rname, (nodes, card, deg) in recoveries(N).items():
        for tname, (u, Gu) in tests.items():
            err = float(np.abs(G_of_recovery(card, deg, u(nodes), Ytest) - Gu(Ytest)).max())
            res.append(dict(N=N, recovery=rname, test=tname, error=err))
            print("N=%3d %-12s u=%-12s  %.2e" % (N, rname, tname, err), flush=True)
json.dump(res, open("results_E7.json", "w"), indent=1)
fig, axs = plt.subplots(1, 3, figsize=(9.8, 3.0))
sty = {"interp": ("o-", "interpolation"), "filter_1.5n": ("^-", "filter m=1.5n"), "filter_2n": ("s--", "filter m=2n (VP)")}
for ax, tname in zip(axs, tests):
    for r, (mk, lab) in sty.items():
        ax.loglog(Ns, [x["error"] for x in res if x["recovery"] == r and x["test"] == tname], mk, ms=4, label=lab)
    ax.set_title(r"$u=%s$" % tname, fontsize=9); ax.set_xlabel("N (sensors)"); ax.set_xticks(Ns); ax.set_xticklabels([str(n) for n in Ns]); ax.minorticks_off()
axs[0].set_ylabel(r"$\|G(Eu)-G(u)\|_\infty$"); axs[0].legend(fontsize=6)
fig.tight_layout(); fig.savefig("figs/E7_equal_sensors.pdf"); fig.savefig("figs/E7_equal_sensors.png")
