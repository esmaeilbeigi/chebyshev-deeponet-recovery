"""Experiments E0 (sanity checks of the lemma), E1 (Lebesgue constants), E2a (encoding error on worst-case inputs,
exact linear DeepONet), E4 (rates, at equal number of samples), E5 (noise amplification), E6 (no uniform convergence
on balls). Exact arithmetic, no training."""
import os, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, NullFormatter
from numpy.polynomial import chebyshev as C
from core import *

os.makedirs("figs", exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150})
th = np.linspace(0, np.pi, 20001); Y = np.cos(th)
res = {}

def logticks(ax, ticks):
    ax.set_xticks(ticks); ax.xaxis.set_major_formatter(ScalarFormatter()); ax.xaxis.set_minor_formatter(NullFormatter())

# ---------------- E0: sanity checks of Lemma (VP encoder) ----------------
def fejer(m, t):
    t = np.asarray(t, float); s = np.sin(t / 2); out = np.full_like(t, float(m + 1))
    ok = np.abs(s) > 1e-12
    out[ok] = (np.sin((m + 1) * t[ok] / 2) / s[ok]) ** 2 / (m + 1)
    return out
rngc = np.random.default_rng(0); e0 = []
for n in [4, 16, 64, 256]:
    c = rngc.standard_normal(n + 1) / (1 + np.arange(n + 1)); p = lambda y, c=c: C.chebval(y, c)
    rep_I = np.abs(interp_cardinal_matrix(n, Y) @ p(cheb1_nodes(n)) - p(Y)).max()
    rep_V = np.abs(vp_cardinal_matrix(n, Y) @ p(lobatto_nodes(n)) - p(Y)).max()
    tt = rngc.uniform(-np.pi, np.pi, 200)
    ident = np.abs(vp_kernel(tt, n) - (2 * fejer(2 * n - 1, tt) - fejer(n - 1, tt))).max()
    N = 4 * n; thj = 2 * np.pi * np.arange(N) / N
    avg = max(abs(fejer(m, tt[:, None] - thj[None, :]).mean(axis=1) - 1).max() for m in (2 * n - 1, n - 1))
    e0.append(dict(n=n, reproduce_interp=float(rep_I), reproduce_vp=float(rep_V), kernel_identity=float(ident), fejer_average=float(avg)))
    print("E0 n=%3d  reproduction: interp %.1e  VP %.1e | V_n=2K_{2n-1}-K_{n-1}: %.1e | Fejer node average = 1: %.1e" % (n, rep_I, rep_V, ident, avg))
res["E0"] = e0

# ---------------- E1: norms of the two encoders ----------------
ns = [2, 4, 8, 16, 32, 64, 128, 256, 512]
Lam, Mn = [], []
for n in ns:
    Lam.append(lebesgue_function(interp_cardinal_matrix(n, Y)).max())
    Mn.append(lebesgue_function(vp_cardinal_matrix(n, Y)).max())
res["E1"] = {"n": ns, "Lambda_n_interp": Lam, "norm_E_n_VP": Mn}
nn = np.array(ns, float)
fig, ax = plt.subplots(figsize=(4.2, 3.0))
ax.semilogx(ns, Lam, "o-", label=r"interpolation $\Lambda_n=\|I_n\|$")
ax.semilogx(ns, Mn, "s-", label=r"de la Vallée-Poussin $\|E_n\|$")
ax.semilogx(ns, 2 / np.pi * np.log(nn + 1) + 1, "k--", lw=0.8, label=r"$\frac{2}{\pi}\log(n+1)+1$")
ax.set_xlabel("n"); ax.set_ylabel("operator norm on C[-1,1]"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig("figs/E1_norms.pdf"); fig.savefig("figs/E1_norms.png"); plt.close(fig)

# ---------------- E2a: errors on worst-case inputs (exact linear DeepONet == encoder-recovery) ----------------
def err_on(cardfn_matrix, nodes, u, extra=None):
    """sup |E u - u| on the grid Y (and at the extra point, if given); E u is built from the nodal values u(nodes)."""
    a = u(nodes)
    e = np.abs(cardfn_matrix(Y) @ a - u(Y)).max()
    if extra is not None:
        e = max(e, abs(float((cardfn_matrix(np.array([extra])) @ a)[0]) - float(u(extra))))
    return e

ns2 = [4, 8, 16, 32, 64, 128, 256]
rows = []
for n in ns2:
    xi, xv = cheb1_nodes(n), lobatto_nodes(n)
    CI = lambda y, n=n: interp_cardinal_matrix(n, y); CV = lambda y, n=n: vp_cardinal_matrix(n, y)
    # --- interpolation: worst case at y*=+-1 (not a node), plain and with a spike at y*
    sg_i, ystar_i, lam_i = worst_case_input_interp(n, Y)
    u_i = pw_linear(sg_i, xi)
    val = -float(np.sign((CI(np.array([ystar_i])) @ sg_i)[0])); u_is = spike_input(xi, sg_i, ystar_i, val)
    I_on_uI = err_on(CI, xi, u_i); I_on_uIs = err_on(CI, xi, u_is, ystar_i)
    # --- VP: maximiser is a node; spike at a nearby non-node point
    sg_v, ystar_v, lam_v = worst_case_input_vp(n, Y)
    u_v = pw_linear(sg_v, xv)
    y0 = ystar_v + 1e-4 / n ** 2
    val = -float(np.sign((CV(np.array([y0])) @ sg_v)[0])); u_vs = spike_input(xv, sg_v, y0, val)
    V_on_uV = err_on(CV, xv, u_v); V_on_uVs = err_on(CV, xv, u_vs, y0)
    rows.append(dict(n=n, Lambda=lam_i, normE=lam_v, ystar_I=float(ystar_i), ystar_V=float(ystar_v),
                     I_on_uI=I_on_uI, I_on_uI_spike=I_on_uIs, V_on_uV=V_on_uV, V_on_uV_spike=V_on_uVs,
                     V_on_uI=err_on(CV, xv, u_i), I_on_uV=err_on(CI, xi, u_v),
                     sup_I_uI=np.abs(CI(Y) @ u_i(xi)).max()))
res["E2a"] = rows
fig, ax = plt.subplots(figsize=(4.2, 3.0))
nl = [r["n"] for r in rows]
ax.semilogx(nl, [r["I_on_uI_spike"] for r in rows], "o-", c="C0", label=r"interpolation, $u_n$ with spike ($=\Lambda_n+1$)")
ax.semilogx(nl, [r["I_on_uI"] for r in rows], "o--", c="C0", ms=3, label=r"interpolation, plain $u_n$ ($=\Lambda_n-1$)")
ax.semilogx(nl, [r["V_on_uV_spike"] for r in rows], "s-", c="C1", label=r"VP encoder, $u_n$ with spike")
ax.semilogx(nl, [r["V_on_uV"] for r in rows], "s--", c="C1", ms=3, label=r"VP encoder, plain $u_n$")
ax.axhline(1 + max(Mn), color="k", ls=":", lw=0.8); ax.text(4, 1 + max(Mn) + 0.08, r"$1+\|E_n\|=2.5$", fontsize=7)
ax.set_xlabel("n"); ax.set_ylabel(r"$\|G_n(S_nu_n)-u_n\|_\infty$,  $\|u_n\|_\infty=1$"); ax.legend(fontsize=6, loc="upper left")
ax.set_ylim(0, 5.2); logticks(ax, [4, 8, 16, 32, 64, 128, 256])
fig.tight_layout(); fig.savefig("figs/E2a_obstruction_exact.pdf"); fig.savefig("figs/E2a_obstruction_exact.png"); plt.close(fig)

# ---------------- E4: rates, as a function of the number of samples N ----------------
funcs = {
    r"$|x|$ ($k=1$)": lambda x: np.abs(x),
    r"$|x|^3$ ($k=3$)": lambda x: np.abs(x) ** 3,
    r"$1/(1+25x^2)$ (analytic)": lambda x: 1 / (1 + 25 * x ** 2),
}
ns4 = [2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512]
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0))
rates = {}
for name, f in funcs.items():
    eI, eV = [], []
    for n in ns4:
        eI.append(np.abs(interp_cardinal_matrix(n, Y) @ f(cheb1_nodes(n)) - f(Y)).max())
        eV.append(np.abs(vp_cardinal_matrix(n, Y) @ f(lobatto_nodes(n)) - f(Y)).max())
    NI = [n + 1 for n in ns4]; NV = [2 * n + 1 for n in ns4]
    rates[name] = dict(n=ns4, N_interp=NI, N_vp=NV, interp=eI, vp=eV)
    if "analytic" not in name:
        axs[0].loglog(NI, eI, "o-", ms=3, label=name + " interp"); axs[0].loglog(NV, eV, "s--", ms=3, label=name + " VP")
    else:
        axs[1].semilogy(NI, eI, "o-", ms=3, label="interp"); axs[1].semilogy(NV, eV, "s--", ms=3, label="VP")
        # extended-precision VP (80-bit long double) to test whether the 1e-14 plateau is rounding
        ext = []
        Ys = np.cos(np.linspace(0, np.pi, 4001)); PI = np.arccos(np.array(-1, dtype=np.longdouble))
        for n in [64, 96, 128, 192, 256]:
            xl = np.cos(np.arange(2 * n + 1) * PI / (2 * n))
            Ll = vp_cardinal_matrix(n, Ys, np.longdouble); yl = np.clip(Ys.astype(np.longdouble), -1, 1)
            ext.append((n, float(np.abs(Ll @ (1 / (1 + 25 * xl ** 2)) - 1 / (1 + 25 * yl ** 2)).max())))
        rates[name]["vp_longdouble"] = ext
        axs[1].semilogy([2 * n + 1 for n, _ in ext], [e for _, e in ext], "^:", ms=3, c="C3", label="VP (extended precision)")
Nref = np.array([3, 1025.0])
axs[0].loglog(Nref, 2.0 * Nref ** -1.0, "k:", lw=0.8); axs[0].text(60, 2.0 / 60 * 1.5, r"$N^{-1}$", fontsize=7)
axs[0].loglog(Nref, 3.0 * Nref ** -3.0, "k:", lw=0.8); axs[0].text(60, 3.0 / 60 ** 3 * 1.8, r"$N^{-3}$", fontsize=7)
varrho = 0.2 + np.sqrt(1 + 1 / 25); Nr = np.arange(3, 400.0)
axs[1].semilogy(Nr, 3 * varrho ** (-Nr), "k:", lw=0.8); axs[1].text(160, 3 * varrho ** (-160.0) * 6, r"$\varrho^{-N}$", fontsize=7)
axs[1].semilogy(Nr, 3 * varrho ** (-Nr / 2), "k--", lw=0.8); axs[1].text(250, 3 * varrho ** (-250 / 2.0) * 6, r"$\varrho^{-N/2}$", fontsize=7)
axs[1].set_xlim(0, 520); axs[1].set_ylim(1e-18, 2)
axs[0].set_xlabel("N (number of samples)"); axs[1].set_xlabel("N (number of samples)")
axs[0].set_ylabel(r"$\|u-E_nu\|_\infty$"); axs[0].legend(fontsize=6); axs[1].legend(fontsize=6)
axs[0].set_title("algebraic regularity", fontsize=9); axs[1].set_title(r"analytic, $\varrho\approx1.22$", fontsize=9)
fig.tight_layout(); fig.savefig("figs/E4_rates.pdf"); fig.savefig("figs/E4_rates.png"); plt.close(fig)
# equal-N table
eqN = []
for N in [33, 65, 129, 257, 513]:
    row = dict(N=N)
    for name, d in rates.items():
        row[name] = dict(interp=d["interp"][d["n"].index(N - 1)], vp=d["vp"][d["n"].index((N - 1) // 2)])
    eqN.append(row)
res["E4"] = rates; res["E4_equalN"] = eqN

# ---------------- E5: noise amplification ----------------
ns5 = [4, 8, 16, 32, 64, 128, 256]
rng = np.random.default_rng(1)
amp = {"n": ns5, "I_worst": [], "V_worst": [], "I_random": [], "V_random": []}
for n in ns5:
    LI, LV = interp_cardinal_matrix(n, Y), vp_cardinal_matrix(n, Y)
    amp["I_worst"].append(np.abs(LI).sum(axis=1).max()); amp["V_worst"].append(np.abs(LV).sum(axis=1).max())
    amp["I_random"].append(np.mean([np.abs(LI @ rng.choice([-1, 1], LI.shape[1])).max() for _ in range(200)]))
    amp["V_random"].append(np.mean([np.abs(LV @ rng.choice([-1, 1], LV.shape[1])).max() for _ in range(200)]))
res["E5"] = amp
fig, ax = plt.subplots(figsize=(4.2, 3.0))
ax.semilogx(ns5, amp["I_worst"], "o-", label="interpolation, adversarial noise")
ax.semilogx(ns5, amp["I_random"], "o--", label="interpolation, random-sign noise")
ax.semilogx(ns5, amp["V_worst"], "s-", label="VP, adversarial noise")
ax.semilogx(ns5, amp["V_random"], "s--", label="VP, random-sign noise")
ax.set_xlabel("n"); ax.set_ylabel(r"amplification $\|R_n\,\xi\|_\infty/\|\xi\|_\infty$"); ax.legend(fontsize=6.5)
logticks(ax, [4, 8, 16, 32, 64, 128, 256])
fig.tight_layout(); fig.savefig("figs/E5_noise.pdf"); fig.savefig("figs/E5_noise.png"); plt.close(fig)

# ---------------- E6: no uniform convergence on the unit ball ----------------
tab = []
for n in [4, 8, 16, 32]:
    u0_I = lambda y, n=n: np.cos((n + 1) * np.arccos(y))                 # T_{n+1}: zero at the n+1 nodes
    u0_V = lambda y, n=n: (1 - np.cos(4 * n * np.arccos(y))) / 2         # zero at the 2n+1 Lobatto nodes
    # grids that contain the exact maximisers of |u0| so that the norms are 1 to rounding
    YI = np.concatenate([Y, np.cos(np.arange(0, n + 2) * np.pi / (n + 1))])
    YV = np.concatenate([Y, np.cos((2 * np.arange(0, 2 * n) + 1) * np.pi / (4 * n))])
    sI = np.abs(u0_I(cheb1_nodes(n))).max(); sV = np.abs(u0_V(lobatto_nodes(n))).max()
    eI = np.abs(interp_cardinal_matrix(n, YI) @ u0_I(cheb1_nodes(n)) - u0_I(YI)).max()
    eV = np.abs(vp_cardinal_matrix(n, YV) @ u0_V(lobatto_nodes(n)) - u0_V(YV)).max()
    tab.append(dict(n=n, samples_I=float(sI), err_I=float(eI), samples_V=float(sV), err_V=float(eV),
                    norm_I=float(np.abs(u0_I(YI)).max()), norm_V=float(np.abs(u0_V(YV)).max())))
res["E6"] = tab

json.dump(res, open("results_exact.json", "w"), default=float, indent=1)
print("E1:"); [print("  n=%4d  Lambda_n=%.3f  ||E_n||=%.3f" % (n, a, b)) for n, a, b in zip(ns, Lam, Mn)]
print("E2a:")
for r in rows:
    print("  n=%4d  interp: plain %.3f spike %.3f (Lambda+1=%.3f, y*=%+.1f) | VP: plain %.3f spike %.3f (y*=%.1e) | VP on u_I %.3f, I on u_V %.3f"
          % (r["n"], r["I_on_uI"], r["I_on_uI_spike"], r["Lambda"] + 1, r["ystar_I"], r["V_on_uV"], r["V_on_uV_spike"], r["ystar_V"], r["V_on_uI"], r["I_on_uV"]))
print("E5:", {k: np.round(v, 2).tolist() for k, v in amp.items()})
print("E6:", tab)
for name, d in rates.items():
    print("E4", name, "n=256: interp %.2e  VP %.2e" % (d["interp"][ns4.index(256)], d["vp"][ns4.index(256)]))
print("E4 equal N:")
for row in eqN: print("  ", row)
print("E4 VP long double (analytic):", rates[r"$1/(1+25x^2)$ (analytic)"]["vp_longdouble"])
