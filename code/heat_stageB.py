#!/usr/bin/env python3
"""
Stage B: trained DeepONets for the heat operator G_t, with the encoders of Stage A.

For sensor values a in R^N and a recovery R (interp / vp) the target is G_t(R a),
whose sine coefficients are  c(a) = exp(-lam t) * (a @ Ccard)  (Ccard from Stage A).
DeepONet: fixed sine trunk phi_1..phi_q (orthonormal), branch = tanh MLP (2 hidden layers,
width 128) [optionally + linear skip]; loss = MSE of the coefficients = L2 error of the
output function. Adam, exponentially decaying learning rate; pure NumPy back-propagation.

Per run we report (all in the sup norm over 2001 Chebyshev-Lobatto points):
  eps_box : max over 2000 held-out sample vectors of ||F(a) - G_t(R a)||
  for three test inputs u0 (normalised to ||u0||_inf = 1):
    enc   = ||G_t(R S u0) - G_t(u0)||          (encoding error, Stage A)
    net   = ||F(S u0) - G_t(R S u0)||          (network error)
    total = ||F(S u0) - G_t(u0)||
Usage: python heat_stageB.py OUTDIR t N enc seed [skip]
"""
import os, sys, time, csv, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "results", "stageB")
os.makedirs(OUT, exist_ok=True)
import heat_stageA as A

def make_pool(rng, npool):
    """list of (kind, params); evaluated by fun_eval at arbitrary points."""
    pool = []
    for _ in range(npool):
        if rng.random() < 0.5:
            s = rng.uniform(1.5, 4.0)
            c = rng.standard_normal(41) * (1.0 + np.arange(41)) ** (-s)
            pool.append(("cheb", c))
        else:
            sgn = rng.choice([-1.0, 1.0])
            p = rng.choice([1.0, 1.5, 2.0])
            c = 0.0 if rng.random() < 0.3 else rng.uniform(-0.5, 0.5)
            pool.append(("kink", (sgn, p, c)))
    return pool

def fun_eval(f, x):
    kind, par = f
    if kind == "cheb":
        return np.polynomial.chebyshev.chebval(x, par)
    sgn, p, c = par
    return sgn * np.abs(x - c) ** p

def sample_matrix(pool, nodes):
    xg = A.xe
    M = np.empty((len(pool), len(nodes)))
    for i, f in enumerate(pool):
        nrm = np.max(np.abs(fun_eval(f, xg)))
        M[i] = fun_eval(f, nodes) / nrm
    return M

class MLP:
    def __init__(self, nin, nout, width, rng, skip):
        g = lambda a, b: rng.standard_normal((a, b)) * np.sqrt(2.0 / (a + b))
        self.P = {"W1": g(nin, width), "b1": np.zeros(width), "W2": g(width, width), "b2": np.zeros(width),
                  "W3": g(width, nout) * 0.5, "b3": np.zeros(nout)}
        if skip:
            self.P["Ws"] = np.zeros((nin, nout))
        self.skip = skip
    def forward(self, x, cache=False):
        P = self.P
        h1 = np.tanh(x @ P["W1"] + P["b1"]); h2 = np.tanh(h1 @ P["W2"] + P["b2"])
        y = h2 @ P["W3"] + P["b3"]
        if self.skip: y = y + x @ P["Ws"]
        return (y, (x, h1, h2)) if cache else y
    def grads(self, x, ytrue):
        y, (x, h1, h2) = self.forward(x, True)
        d = 2 * (y - ytrue) / x.shape[0]
        G = {"W3": h2.T @ d, "b3": d.sum(0)}
        if self.skip: G["Ws"] = x.T @ d
        d2 = (d @ self.P["W3"].T) * (1 - h2 ** 2)
        G["W2"] = h1.T @ d2; G["b2"] = d2.sum(0)
        d1 = (d2 @ self.P["W2"].T) * (1 - h1 ** 2)
        G["W1"] = x.T @ d1; G["b1"] = d1.sum(0)
        return G, float(np.sum((y - ytrue) ** 2) / x.shape[0])

def train(net, X, Y, steps, rng, lr0=2e-3, lr1=1e-5, batch=256):
    m = {k: np.zeros_like(v) for k, v in net.P.items()}; v2 = {k: np.zeros_like(v) for k, v in net.P.items()}
    b1, b2, eps = 0.9, 0.999, 1e-8
    for it in range(1, steps + 1):
        lr = lr0 * (lr1 / lr0) ** (it / steps)
        idx = rng.integers(0, X.shape[0], batch)
        G, loss = net.grads(X[idx], Y[idx])
        for k in net.P:
            m[k] = b1 * m[k] + (1 - b1) * G[k]; v2[k] = b2 * v2[k] + (1 - b2) * G[k] ** 2
            net.P[k] -= lr * (m[k] / (1 - b1 ** it)) / (np.sqrt(v2[k] / (1 - b2 ** it)) + eps)
    return net

def run(t, N, encname, seed, skip=False, steps=12000, width=128, ntrain=6000, ntest=2000):
    rng = np.random.default_rng(1000 + seed)
    E = [e for e in A.encoders_for(N) if e["name"] == encname][0]
    q = int(np.ceil(np.sqrt(np.log(1e9) / (A.KAPPA * (np.pi / 2) ** 2 * t))))
    q = min(q + 2, A.K)
    damp = np.exp(-A.LAM[:q] * t)
    Cc = (E["card"](A.xq) * A.wq[:, None]).T @ A.PHIQ                  # [N,K]
    Cc = Cc[:, :q]
    pool = make_pool(rng, ntrain + ntest)
    Xall = sample_matrix(pool, E["nodes"])
    Yall = (Xall @ Cc) * damp
    Xtr, Ytr, Xte, Yte = Xall[:ntrain], Yall[:ntrain], Xall[ntrain:], Yall[ntrain:]
    net = MLP(N, q, width, rng, skip)
    t0 = time.time()
    train(net, Xtr, Ytr, steps, rng)
    PH = A.PHIE[:, :q]
    F = lambda a: net.forward(a)
    eps_box = float(np.max(np.abs((F(Xte) - Yte) @ PH.T)))
    eps_train_l2 = float(np.mean(np.sum((F(Xtr) - Ytr) ** 2, axis=1)))
    res = dict(t=t, N=N, enc=encname, seed=seed, skip=int(skip), q=q, eps_box=eps_box,
               train_mse=eps_train_l2, secs=time.time() - t0)
    for kind in A.KINDS:
        u0 = A.u0_fun(kind)
        nrm = np.max(np.abs(u0(A.xe)))
        a = (u0(E["nodes"]) / nrm)[None, :]
        cref = A.ref_coef(A.u0_fun(kind))[:q] / nrm * damp
        cenc = (a @ Cc)[0] * damp
        cnet = F(a)[0]
        sup = lambda c: float(np.max(np.abs(PH @ c)))
        res[f"enc_{kind}"] = sup(cenc - cref)
        res[f"net_{kind}"] = sup(cnet - cenc)
        res[f"tot_{kind}"] = sup(cnet - cref)
    return res

if __name__ == "__main__":
    t = float(sys.argv[2]); N = int(sys.argv[3]); enc = sys.argv[4]; seed = int(sys.argv[5])
    skip = len(sys.argv) > 6 and sys.argv[6] == "skip"
    steps = int(os.environ.get("STEPS", 12000))
    r = run(t, N, enc, seed, skip, steps=steps)
    print(json.dumps(r))
    with open(os.path.join(OUT, "stageB_runs.jsonl"), "a") as f:
        f.write(json.dumps(r) + "\n")
