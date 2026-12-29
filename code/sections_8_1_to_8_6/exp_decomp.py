"""E3: error decomposition for the nonlinear operator G(u)(y) = int_{-1}^y u(t)^2 dt, VP encoder (stable case).
Trained Chebyshev-trunk DeepONet on the VP samples.  Reports network error, encoding error, total error, for several seeds.
usage: python exp_decomp.py [ns=2,4,8,16,32] [seeds=3] [tag=E3]
Hyper-parameters: n<=16: lr0=2e-3, 15000 steps;  n=32: lr0=1e-3, 25000 steps.  Training points in y: max(97, 2(4n+1)),
i.e. always at least twice as many points as trunk functions q=4n+1 (with fewer points the network is under-determined
off the training grid)."""
import os, sys, numpy as np, json, time
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, NullFormatter
from numpy.polynomial.legendre import leggauss
from core import *; from donet import *
os.makedirs("figs", exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150})

def quad_setup(n, y, L):
    s, w = leggauss(L)
    t = -1 + (y[:, None] + 1) * (s[None, :] + 1) / 2              # (M,L)
    W = (y[:, None] + 1) / 2 * w[None, :]
    P = vp_cardinal_matrix(n, t.ravel())                            # (M*L, N)
    return P, W
def G_of_samples(A, P, W, M, L, chunk=400):                        # A:(B,N) samples -> G(E_n u)(y_m), exact quadrature
    out = np.empty((len(A), M))
    for i in range(0, len(A), chunk):
        pv = (A[i:i + chunk] @ P.T).reshape(-1, M, L)
        out[i:i + chunk] = (pv ** 2 * W[None]).sum(-1)
    return out

def sampler_factory(nodes):
    N = len(nodes)
    def sampler(B, rng):
        a = np.empty((B, N)); xx = np.linspace(-1, 1, 161)
        for i in range(B):
            if rng.random() < 0.5:
                k = np.arange(len(nodes)); s = rng.uniform(1.5, 4)
                c = rng.standard_normal(len(nodes)) * (1 + k) ** (-s)
                f = np.polynomial.chebyshev.chebval(nodes, c); sc = np.abs(np.polynomial.chebyshev.chebval(xx, c)).max()
                a[i] = f / sc
            else:
                cc = rng.uniform(-.8, .8); p = rng.uniform(1, 3)
                f = np.abs(nodes - cc) ** p; sc = np.abs(xx - cc).max() ** p
                a[i] = rng.choice([-1, 1]) * f / sc
        return a
    return sampler

# test inputs u and exact G(u)(y) = int_{-1}^y u^2.   (|x|^{3/2}, |x| lie close to the training families; 1/(1+25x^2) is analytic)
F = lambda x: x / (2 * (1 + 25 * x ** 2)) + np.arctan(5 * x) / 10
tests = {"|x|^{3/2}": (lambda x: np.abs(x) ** 1.5, lambda y: (1 + np.sign(y) * np.abs(y) ** 4) / 4),
         "|x|": (lambda x: np.abs(x), lambda y: (y ** 3 + 1) / 3),
         "1/(1+25x^2)": (lambda x: 1 / (1 + 25 * x ** 2), lambda y: F(y) - F(-1.0))}

ns = [int(v) for v in sys.argv[1].split(',')] if len(sys.argv) > 1 else [2, 4, 8, 16, 32]
SEEDS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
TAG = sys.argv[3] if len(sys.argv) > 3 else 'E3'
res = []
Ytest = np.cos(np.linspace(0, np.pi, 1201))
for n in ns:
    t0 = time.time(); nodes = lobatto_nodes(n); N = len(nodes); L = 2 * n + 6
    LR0, STEPS = (2e-3, 15000) if n <= 16 else (1e-3, 25000)
    Ytr = np.cos(np.linspace(0, np.pi, max(97, 2 * (4 * n + 1))))
    Ptr, Wtr = quad_setup(n, Ytr, L); Pte, Wte = quad_setup(n, Ytest, L)
    for seed in range(SEEDS):
        net = DeepONetCT(N, q=4 * n + 1, H=128, seed=100 * seed + n); sampler = sampler_factory(nodes); rng = np.random.default_rng(100 * seed + n)
        pool = sampler(6000, rng); Tpool = G_of_samples(pool, Ptr, Wtr, len(Ytr), L)      # fixed training pool
        for s in range(STEPS):
            lr = LR0 * (0.02 ** (s / STEPS)); idx = rng.integers(0, len(pool), 128)
            loss = net.step(pool[idx], Ytr, Tpool[idx], lr)
        for name, (u, Gu) in tests.items():
            a = u(nodes)[None, :]
            GEn = G_of_samples(a, Pte, Wte, len(Ytest), L)[0]           # G(E_n u), exact
            out = net(a, Ytest)[0]
            row = dict(n=n, seed=seed, test=name, n_train_y=len(Ytr), network=float(np.abs(out - GEn).max()),
                       encoding=float(np.abs(GEn - Gu(Ytest)).max()), total=float(np.abs(out - Gu(Ytest)).max()), train_loss=float(loss))
            res.append(row)
            print("n=%2d seed %d u=%-12s network %.2e  encoding %.2e  total %.2e" % (n, seed, name, row["network"], row["encoding"], row["total"]), flush=True)
    print("   n=%d done (%.0fs)" % (n, time.time() - t0), flush=True)
json.dump(res, open("results_%s.json" % TAG, "w"), indent=1)

names = list(tests)
fig, axs = plt.subplots(1, 3, figsize=(9.6, 3.0), sharey=True)
for ax, name in zip(axs, names):
    r = [x for x in res if x["test"] == name]; nl = sorted(set(x["n"] for x in r))
    agg = lambda key, f: [f([x[key] for x in r if x["n"] == n]) for n in nl]
    for key, mk, ls, lab in [("total", "o", "-", "total error"), ("encoding", "s", "--", r"encoding $\|G(E_nu)-G(u)\|$"),
                             ("network", "^", ":", r"network $\|G_n(S_nu)-G(E_nu)\|$")]:
        m = agg(key, np.mean); lo = agg(key, np.min); hi = agg(key, np.max)
        ax.loglog(nl, m, mk + ls, label=lab); ax.fill_between(nl, lo, hi, alpha=0.15)
    ax.set_title(r"$u=%s$" % name, fontsize=9); ax.set_xlabel("n")
    ax.set_xticks(nl); ax.xaxis.set_major_formatter(ScalarFormatter()); ax.xaxis.set_minor_formatter(NullFormatter())
axs[0].set_ylabel("sup-norm error (mean, min-max over seeds)"); axs[0].legend(fontsize=6.3)
fig.tight_layout(); fig.savefig("figs/%s_decomposition.pdf" % TAG); fig.savefig("figs/%s_decomposition.png" % TAG)
