#!/usr/bin/env python3
"""
Stage A: encoding error of three recovery maps through the exact heat solution operator.

  u_t = kappa u_xx on (-1,1), u(+-1,t)=0, G_t u0 = sum_k <u0,phi_k> exp(-lam_k t) phi_k,
  phi_k(x) = sin(k pi (x+1)/2),  lam_k = kappa (k pi/2)^2,  <phi_k,phi_k> = 1.

Encoders (same conventions as main_final_r3.tex, Sec. 2.3 and 8.6):
  interp : interpolation at the N Chebyshev points of the first kind (n = N-1)
  f15    : filter E_{n,m} of Prop. 2.5, m = N-1, n = floor(2m/3)
  vp     : filter with m = 2n (Lemma 2.4), N = 2n+1

Each recovery is E f = sum_k f(x_k) l_k, with l_k given in closed Chebyshev form
(no barycentric evaluation, no cancellation). Only the sensor counts match between interpolation and the Lobatto filters.

Outputs (in OUT): heat_stageA_results.csv, figures heatA_enc_full.pdf, heatA_enc_interior.pdf,
heatA_noise.pdf, and a log of the self-tests.
"""
import os, sys, csv, time
import numpy as np
from numpy.polynomial.legendre import leggauss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("HEAT_OUT", os.path.join(HERE, "..", "results", "stageA"))

KAPPA = 1.0
K = 600                       # sine modes: exp(-lam_K t) < 3e-39 for t >= 1e-4
TIMES = [0.0, 1e-4, 1e-3, 1e-2, 1e-1]
NS = [17, 33, 65, 129, 257]
INTERIOR = 0.5                # "interior" = |x| <= INTERIOR
DELTAS = [1e-6, 1e-3]
Q = 2500                      # Gauss-Legendre points on [-1,1] for polynomial data
QS = 4000                     # points per half interval (after x = s^3) for u0
NRAND = 200
rng = np.random.default_rng(0)

kk = np.arange(1, K + 1)
LAM = KAPPA * (kk * np.pi / 2) ** 2


def phi(x):
    return np.sin(np.outer(x + 1.0, kk) * np.pi / 2)


# ----------------------------------------------------------------- encoders
def make_interp(N):
    n = N - 1
    th_k = (2 * np.arange(N) + 1) * np.pi / (2 * N)
    l = np.arange(1, n + 1)
    Tk = np.cos(np.outer(l, th_k))
    def card(x):
        th = np.arccos(np.clip(x, -1, 1))
        return (1 + 2 * np.cos(np.outer(th, l)) @ Tk) / N
    return dict(name="interp", nodes=np.cos(th_k), card=card, n=n, m=None, N=N)


def make_filter(n, m, name):
    th_k = np.pi * np.arange(m + 1) / m
    l = np.arange(1, m)
    c = np.where(l <= n, 1.0, (m - l) / (m - n))
    s = np.full(m + 1, 2.0); s[[0, m]] = 1.0
    Tk = np.cos(np.outer(l, th_k)) * c[:, None]
    def card(x):
        th = np.arccos(np.clip(x, -1, 1))
        return (1 + 2 * np.cos(np.outer(th, l)) @ Tk) * s / (2 * m)
    return dict(name=name, nodes=np.cos(th_k), card=card, n=n, m=m, N=m + 1)


def encoders_for(N):
    m = N - 1
    out = [make_interp(N), make_filter(int(np.floor(2 * m / 3)), m, "f15")]
    assert N % 2 == 1
    n = (N - 1) // 2
    out.append(make_filter(n, 2 * n, "vp"))
    return out


# ----------------------------------------------------------------- data
def v_fun(kind):
    if kind == "abs1":   return lambda x: np.abs(x)
    if kind == "abs32":  return lambda x: np.abs(x) ** 1.5
    if kind == "runge":  return lambda x: 1.0 / (1.0 + 25.0 * x ** 2)
    raise ValueError


def u0_fun(kind):
    v = v_fun(kind)
    return lambda x: (1.0 - x ** 2) * v(x)


KINDS = ["runge", "abs32", "abs1"]
LABEL = {"runge": r"$u_0=(1-x^2)/(1+25x^2)$",
         "abs32": r"$u_0=(1-x^2)|x|^{3/2}$",
         "abs1":  r"$u_0=(1-x^2)|x|$"}

xq, wq = leggauss(Q)
PHIQ = phi(xq)
s_, ws_ = leggauss(QS)
s_ = (s_ + 1) / 2; ws_ = ws_ / 2
xh = s_ ** 3; wh = ws_ * 3 * s_ ** 2          # x = s^3 on [0,1]: kink at 0 becomes smooth
PHIH_P, PHIH_M = phi(xh), phi(-xh)


def ref_coef(u0):
    return (wh * u0(xh)) @ PHIH_P + (wh * u0(-xh)) @ PHIH_M


xe = np.cos(np.pi * np.arange(0, 2001) / 2000)       # evaluation grid (includes 0, +-1)
PHIE = phi(xe)
INT = np.abs(xe) <= INTERIOR + 1e-14


def sup(e, mask=None):
    return float(np.max(np.abs(e if mask is None else e[mask])))


# ----------------------------------------------------------------- self-tests
def selftests(log):
    ok = True
    # 1. norms of the encoders and reproduction of P_n
    for N in [17, 65, 129, 257]:
        for E in encoders_for(N):
            L = np.abs(E["card"](xe)).sum(axis=1)
            nrm = L.max()
            # reproduction of random polynomials of degree n (Chebyshev basis)
            n = E["n"]
            a = rng.standard_normal(n + 1)
            p = lambda x: np.polynomial.chebyshev.chebval(x, a)
            rep = np.max(np.abs(E["card"](xe) @ p(E["nodes"]) - p(xe)))
            msg = f"[test] N={N:3d} {E['name']:6s} n={n:3d} m={E['m']}  ||E||={nrm:.6f}  reproduction err={rep:.2e}"
            if E["name"] == "vp":
                msg += f"  | ||E||-3/2 = {nrm-1.5:+.1e}"
                ok &= abs(nrm - 1.5) < 1e-9
            if E["name"] == "interp":
                msg += f"  | 2/pi log(n+1)+1 = {2/np.pi*np.log(n+1)+1:.4f}"
            ok &= rep < 1e-10
            log.append(msg)
    # 2. reference coefficients: split+substitution vs single Gauss-Legendre (smooth data only)
    u0 = u0_fun("runge")
    c_ref = ref_coef(u0)
    c_gl = (wq * u0(xq)) @ PHIQ
    d = np.max(np.abs(c_ref - c_gl))
    log.append(f"[test] runge: max|coef(split) - coef(GL)| = {d:.2e}")
    ok &= d < 1e-12
    # 3. sine coefficients of a known function: u=(1-x^2)  ->  exact formula
    c_ex = np.zeros(K)
    k_odd = kk[kk % 2 == 1]
    # int_{-1}^1 (1-x^2) sin(k pi (x+1)/2) dx = 16 (1-(-1)^k... ) computed by high-order check instead:
    f = lambda x: 1 - x ** 2
    c_a = ref_coef(f); c_b = (wq * f(xq)) @ PHIQ
    log.append(f"[test] (1-x^2): split vs GL = {np.max(np.abs(c_a-c_b)):.2e}")
    ok &= np.max(np.abs(c_a - c_b)) < 1e-12
    # 4. heat solution of a single eigenmode, G_t phi_3 = exp(-lam_3 t) phi_3
    cphi = (wq * np.sin(3 * np.pi * (xq + 1) / 2)) @ PHIQ
    log.append(f"[test] eigenmode: |c_3-1| = {abs(cphi[2]-1):.1e}, others max = {np.max(np.abs(np.delete(cphi,2))):.1e}")
    ok &= abs(cphi[2] - 1) < 1e-12 and np.max(np.abs(np.delete(cphi, 2))) < 1e-12
    # 5. truncation: exp(-lam_K t) at smallest positive t
    tmin = min(t for t in TIMES if t > 0)
    log.append(f"[test] exp(-lam_K t_min) = {np.exp(-LAM[-1]*tmin):.1e}")
    ok &= np.exp(-LAM[-1] * tmin) < 1e-30
    log.append(f"[test] ALL OK = {ok}")
    return ok


# ----------------------------------------------------------------- main experiment
def main():
    os.makedirs(OUT, exist_ok=True)
    log = []
    t0 = time.time()
    ok = selftests(log)
    print("\n".join(log), flush=True)
    if not ok:
        print("self-test failed"); sys.exit(1)
    open(os.path.join(OUT, "selftests.log"), "w").write("\n".join(log) + "\n")

    rows = []
    cref = {k: ref_coef(u0_fun(k)) for k in KINDS}
    for N in NS:
        for E in encoders_for(N):
            cardq = E["card"](xq)                         # [Q,N]
            Ccard = (cardq * wq[:, None]).T @ PHIQ        # [N,K] sine coefficients of the cardinal functions
            carde = E["card"](xe)                         # [X,N]
            lebesgue = np.abs(carde).sum(axis=1)
            for t in TIMES:
                damp = np.exp(-LAM * t)
                # operator G_t E restricted to the sensors: A[x,k] = (G_t l_k)(x)
                A = carde if t == 0 else PHIE @ (damp[:, None] * Ccard.T)
                abs_row = np.abs(A).sum(axis=1)
                amp_adv, amp_adv_int = abs_row.max(), abs_row[INT].max()
                xi = rng.choice([-1.0, 1.0], size=(N, NRAND))
                R = np.abs(A @ xi)
                amp_rnd, amp_rnd_int = R.max(axis=0).mean(), R[INT].max(axis=0).mean()
                for kind in KINDS:
                    u0 = u0_fun(kind)
                    a = u0(E["nodes"])
                    if t == 0:
                        e = carde @ a - u0(xe)
                    else:
                        d = Ccard.T @ a - cref[kind]
                        e = PHIE @ (damp * d)
                    row = dict(N=N, enc=E["name"], n=E["n"], m=E["m"] if E["m"] else "", t=t, u0=kind,
                               err_full=sup(e), err_int=sup(e, INT),
                               amp_adv=amp_adv, amp_adv_int=amp_adv_int,
                               amp_rnd=amp_rnd, amp_rnd_int=amp_rnd_int, lebesgue=lebesgue.max())
                    # realised error with sensor noise of size delta
                    xs = int(np.argmax(abs_row))
                    for dl in DELTAS:
                        s_adv = np.sign(A[xs]) * (np.sign(e[xs]) if e[xs] != 0 else 1.0)
                        row[f"err_adv_{dl:g}"] = sup(e + dl * (A @ s_adv))
                        xr = rng.choice([-1.0, 1.0], size=(N, NRAND))
                        row[f"err_rnd_{dl:g}"] = float(np.mean(np.max(np.abs(e[:, None] + dl * (A @ xr)), axis=0)))
                    rows.append(row)
        print(f"N={N} done  ({time.time()-t0:.0f}s)", flush=True)

    keys = list(rows[0].keys())
    with open(os.path.join(OUT, "heat_stageA_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    figures(rows)
    return rows


# ----------------------------------------------------------------- figures
STYLE = {"interp": dict(color="tab:blue", marker="o", ls="-", label="interpolation"),
         "f15":    dict(color="tab:orange", marker="^", ls="-", label=r"filter $m\approx1.5n$"),
         "vp":     dict(color="tab:green", marker="s", ls="--", label=r"filter $m=2n$ (VP)")}


def sel(rows, **kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def figures(rows):
    tpl = [t for t in TIMES]
    for field, fname, ttl in [("err_full", "heatA_enc_full.pdf", r"$\sup_{|x|\leq1}$"),
                              ("err_int", "heatA_enc_interior.pdf", r"$\sup_{|x|\leq0.5}$")]:
        fig, axs = plt.subplots(len(tpl), len(KINDS), figsize=(10, 2.3 * len(tpl)), sharex=True)
        for i, t in enumerate(tpl):
            for j, kind in enumerate(KINDS):
                ax = axs[i, j]
                for enc, st in STYLE.items():
                    rr = sorted(sel(rows, enc=enc, t=t, u0=kind), key=lambda r: r["N"])
                    ax.loglog([r["N"] for r in rr], [max(r[field], 1e-17) for r in rr], **st, ms=4)
                ax.grid(alpha=.3)
                ax.set_xticks(NS); ax.set_xticklabels([str(n) for n in NS]); ax.minorticks_off()
                if i == 0: ax.set_title(LABEL[kind], fontsize=9)
                if j == 0: ax.set_ylabel(f"$t={t:g}$\n" + r"$\|G_t(Eu_0)-G_t(u_0)\|_\infty$" if i == 0 else f"$t={t:g}$", fontsize=8)
                if i == len(tpl) - 1: ax.set_xlabel("N (sensors)")
        axs[0, 0].legend(fontsize=6)
        fig.suptitle(f"Encoding error through the heat operator, {ttl}", fontsize=10)
        fig.tight_layout(); fig.savefig(os.path.join(OUT, fname)); plt.close(fig)

    # noise amplification vs t
    fig, axs = plt.subplots(1, 3, figsize=(10, 3), sharey=True)
    for ax, N in zip(axs, [17, 65, 257]):
        for enc, st in STYLE.items():
            rr = sorted([r for r in rows if r["enc"] == enc and r["N"] == N and r["u0"] == KINDS[0]], key=lambda r: r["t"])
            tt = [r["t"] if r["t"] > 0 else 1e-5 for r in rr]
            ax.semilogx(tt, [r["amp_adv"] for r in rr], **st, ms=4)
            ax.semilogx(tt, [r["amp_rnd"] for r in rr], color=st["color"], marker=st["marker"], ls=":", ms=3, alpha=.6)
        ax.set_title(f"N={N}", fontsize=9); ax.set_xlabel(r"$t$   (leftmost point: $t=0$)"); ax.grid(alpha=.3)
    axs[0].set_ylabel(r"$\|G_tR\,\xi\|_\infty/\|\xi\|_\infty$ (solid: worst case, dotted: random sign)")
    axs[0].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "heatA_noise.pdf")); plt.close(fig)


if __name__ == "__main__":
    main()
