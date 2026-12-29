"""E2b: trained DeepONets (Chebyshev trunk, trained branch) for G = Id.  Interpolatory (n+1 nodes) vs stable VP (2n+1 nodes) encoders.
Networks are trained to be accurate on the natural input box |a_j|<=1 (which contains all samples of unit-norm functions).
Several seeds; an ablation without the linear skip connection (pure tanh branch) is run for one seed.
usage: python exp_trained.py [seeds=3] [steps=20000]"""
import os, sys, numpy as np, json, time
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, NullFormatter
from core import *; from donet import *
os.makedirs("figs", exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150})
th = np.linspace(0, np.pi, 4001); Y = np.cos(th)
SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 20000

def make_sampler(N, nodes):
    def sampler(B, rng):
        a = np.empty((B, N)); k = B // 3
        a[:k] = rng.uniform(-1, 1, (k, N))                                # uniform in the box
        a[k:2 * k] = rng.choice([-1.0, 1.0], (k, N))                       # vertices of the box (includes extremal sign patterns)
        for i in range(2 * k, B):                                          # samples of smooth / kinked random functions
            c = rng.uniform(-1, 1); p = rng.uniform(1, 3)
            f = np.abs(nodes - c) ** p; f = f / max(1e-12, f.max()) * rng.choice([-1, 1]) + rng.uniform(-.3, .3)
            a[i] = np.clip(f, -1, 1)
        return a
    return sampler

def run(n, name, seed, skip=True):
    nodes, cardfn = (cheb1_nodes(n), interp_cardinal_matrix) if name == "interp" else (lobatto_nodes(n), vp_cardinal_matrix)
    N = len(nodes)
    target = lambda A, y, cardfn=cardfn, n=n: A @ cardfn(n, y).T                 # G o R_n = recovered polynomial
    net = DeepONetCT(N, q=2 * n + 1, H=64, seed=1000 * seed + n, skip=skip)
    train(net, make_sampler(N, nodes), target, steps=STEPS, lr0=3e-3, seed=1000 * seed + n)
    # empirical network accuracy on held-out box inputs (a proxy for the sup over the box; 2000 draws of the training mixture)
    rng = np.random.default_rng(999); Atest = make_sampler(N, nodes)(2000, rng)
    eps_box = np.abs(net(Atest, Y) - Atest @ cardfn(n, Y).T).max()
    # worst-case inputs: plain piecewise-linear u_n and u_n with a spike (same nodal data, so the same network output)
    if name == "interp":
        sg, ys, lam = worst_case_input_interp(n, Y); y0 = ys
    else:
        sg, ys, lam = worst_case_input_vp(n, Y); y0 = ys + 1e-4 / n ** 2
    u = pw_linear(sg, nodes); a = u(nodes)[None, :]
    val = -float(np.sign((cardfn(n, np.array([y0])) @ sg)[0])); us = spike_input(nodes, sg, y0, val)
    Yx = np.append(Y, y0)
    out = net(a, Yx)[0]; enc = (a @ cardfn(n, Yx).T)[0]
    return dict(eps_box=float(eps_box), eps_worst=float(np.abs(out - enc).max()),
                total=float(np.abs(out[:-1] - u(Y)).max()), encoding=float(np.abs(enc[:-1] - u(Y)).max()),
                total_spike=float(np.abs(out - us(Yx)).max()), encoding_spike=float(np.abs(enc - us(Yx)).max()))

out = []
for n in [4, 8, 16, 32]:
    row = dict(n=n)
    for name in ["interp", "vp"]:
        t0 = time.time(); runs = [run(n, name, s) for s in range(SEEDS)]
        row[name] = {k: [r[k] for r in runs] for k in runs[0]}
        m = {k: float(np.mean(v)) for k, v in row[name].items()}
        print("n=%3d %-6s eps_box mean %.2e max %.2e | eps(worst a) %.2e | encoding %.3f total %.3f | spike: encoding %.3f total %.3f  (%.0fs)" % (
            n, name, m["eps_box"], max(row[name]["eps_box"]), m["eps_worst"], m["encoding"], m["total"], m["encoding_spike"], m["total_spike"], time.time() - t0), flush=True)
    # ablation: no linear skip (pure tanh branch), one seed
    row["ablation_noskip"] = {name: run(n, name, 0, skip=False) for name in ["interp", "vp"]}
    print("n=%3d  no-skip ablation: interp eps_box %.2e total %.3f | vp eps_box %.2e total %.3f" % (
        n, row["ablation_noskip"]["interp"]["eps_box"], row["ablation_noskip"]["interp"]["total"],
        row["ablation_noskip"]["vp"]["eps_box"], row["ablation_noskip"]["vp"]["total"]), flush=True)
    out.append(row)
json.dump(out, open("results_E2b.json", "w"), indent=1)

ns = [r["n"] for r in out]; mean = lambda r, k, f: float(np.mean(r[k][f]))
fig, ax = plt.subplots(figsize=(4.2, 3.0))
ax.semilogx(ns, [mean(r, "interp", "total_spike") for r in out], "o-", c="C0", label="interpolatory, $u_n$ with spike")
ax.semilogx(ns, [mean(r, "interp", "total") for r in out], "o--", c="C0", ms=3, label="interpolatory, plain $u_n$")
ax.semilogx(ns, [mean(r, "vp", "total_spike") for r in out], "s-", c="C1", label="VP, $u_n$ with spike")
ax.semilogx(ns, [mean(r, "vp", "total") for r in out], "s--", c="C1", ms=3, label="VP, plain $u_n$")
ax.semilogx(ns, [mean(r, "interp", "eps_box") for r in out], "o:", c="C2", label=r"interp: $\varepsilon_n$ on box")
ax.semilogx(ns, [mean(r, "vp", "eps_box") for r in out], "s:", c="C3", label=r"VP: $\varepsilon_n$ on box")
ax.set_yscale("log"); ax.set_xlabel("n"); ax.set_ylabel(r"$\|G_n(S_nu_n)-u_n\|_\infty$ (mean over seeds)"); ax.legend(fontsize=5.8, loc="center right")
ax.set_xticks(ns); ax.xaxis.set_major_formatter(ScalarFormatter()); ax.xaxis.set_minor_formatter(NullFormatter())
fig.tight_layout(); fig.savefig("figs/E2b_obstruction_trained.pdf"); fig.savefig("figs/E2b_obstruction_trained.png")
