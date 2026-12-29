"""Standard DeepONet (trained tanh-MLP branch AND trained tanh-MLP trunk) for G = Id, recovery targets G(R_n a) = R_n a.
Library part: sampler, training with warm-up + cosine decay, optional full-batch L-BFGS polish, evaluation."""
import numpy as np, time
from scipy.optimize import minimize
from core import *; from donet import *

TH = np.linspace(0, np.pi, 4001); Y = np.cos(TH)

def make_sampler(N, nodes):                      # identical to exp_trained.py
    def sampler(B, rng):
        a = np.empty((B, N)); k = B // 3
        a[:k] = rng.uniform(-1, 1, (k, N))
        a[k:2 * k] = rng.choice([-1.0, 1.0], (k, N))
        for i in range(2 * k, B):
            c = rng.uniform(-1, 1); p = rng.uniform(1, 3)
            f = np.abs(nodes - c) ** p; f = f / max(1e-12, f.max()) * rng.choice([-1, 1]) + rng.uniform(-.3, .3)
            a[i] = np.clip(f, -1, 1)
        return a
    return sampler

class StdDON(DeepONet):
    """DeepONet from donet.py with optional input scaling a -> a*scale and a flat-parameter interface for L-BFGS."""
    def __init__(self, N, q, H, seed, scale=1.0, depth=2):
        rng = np.random.default_rng(seed)
        super().__init__(N, q=q, H=H, seed=seed)
        if depth != 2:
            self.branch = MLP([N] + [H] * depth + [q], rng); self.trunk = MLP([1] + [H] * depth + [q], rng)
            self.params = lambda: self.branch.W + self.branch.b + self.trunk.W + self.trunk.b + [self.beta]
            self.m = [np.zeros_like(p) for p in self.params()]; self.v = [np.zeros_like(p) for p in self.params()]
        self.scale = scale
    def __call__(self, A, y): return DeepONet.__call__(self, A * self.scale, y)
    def step(self, A, y, T, lr): return DeepONet.step(self, A * self.scale, y, T, lr)
    def flat(self): return np.concatenate([p.ravel() for p in self.params()])
    def setflat(self, x):
        i = 0
        for p in self.params():
            p[...] = x[i:i + p.size].reshape(p.shape); i += p.size
    def loss_grad(self, A, y, T):
        As = A * self.scale
        O = DeepONet.__call__(self, As, y); R = O - T; dO = 2 * R / R.size
        gbo = dO @ self._to; gto = dO.T @ self._bo
        gWb, gbb = self.branch.backward(gbo); gWt, gbt = self.trunk.backward(gto)
        g = gWb + gbb + gWt + gbt + [np.array([dO.sum()])]
        return float((R ** 2).mean()), np.concatenate([x.ravel() for x in g])

def adam_train(net, sampler, target, steps, B, M, lr0, warm, lr_end, seed):
    rng = np.random.default_rng(seed)
    for s in range(steps):
        if s < warm: lr = lr0 * (s + 1) / warm
        else: lr = lr_end + 0.5 * (lr0 - lr_end) * (1 + np.cos(np.pi * (s - warm) / max(1, steps - warm)))
        A = sampler(B, rng); y = np.cos(rng.uniform(0, np.pi, M))
        net.step(A, y, target(A, y), lr)

def lbfgs_polish(net, sampler, target, nA, M, maxiter, seed):
    rng = np.random.default_rng(seed + 7); A = sampler(nA, rng); y = np.cos(np.linspace(0, np.pi, M)); T = target(A, y)
    def f(x):
        net.setflat(x); l, g = net.loss_grad(A, y, T); return l, g
    r = minimize(f, net.flat(), jac=True, method="L-BFGS-B", options=dict(maxiter=maxiter, maxcor=30, ftol=1e-16, gtol=1e-12))
    net.setflat(r.x); return r.fun

def evaluate(net, n, name, cardfn, nodes, sampler, N):
    rng = np.random.default_rng(999); At = sampler(2000, rng)
    eps_box = np.abs(net(At, Y) - At @ cardfn(n, Y).T).max()
    if name == "interp": sg, ys, lam = worst_case_input_interp(n, Y); y0 = ys
    else: sg, ys, lam = worst_case_input_vp(n, Y); y0 = ys + 1e-4 / n ** 2
    u = pw_linear(sg, nodes); a = u(nodes)[None, :]
    val = -float(np.sign((cardfn(n, np.array([y0])) @ sg)[0])); us = spike_input(nodes, sg, y0, val)
    Yx = np.append(Y, y0); out = net(a, Yx)[0]; enc = (a @ cardfn(n, Yx).T)[0]
    return dict(eps_box=float(eps_box), eps_worst=float(np.abs(out - enc).max()),
                total=float(np.abs(out[:-1] - u(Y)).max()), encoding=float(np.abs(enc[:-1] - u(Y)).max()),
                total_spike=float(np.abs(out - us(Yx)).max()), encoding_spike=float(np.abs(enc - us(Yx)).max()))

def run(n, name, seed, H=64, q=None, steps=20000, B=128, M=48, lr0=3e-3, warm=0, lr_end=None, scale=1.0, depth=2, lbfgs=0, nA=3000, MLB=129):
    nodes, cardfn = (cheb1_nodes(n), interp_cardinal_matrix) if name == "interp" else (lobatto_nodes(n), vp_cardinal_matrix)
    N = len(nodes); q = q or 2 * n + 1; lr_end = lr_end if lr_end is not None else 0.02 * lr0
    target = lambda A, y: A @ cardfn(n, y).T
    net = StdDON(N, q, H, seed=1000 * seed + n, scale=scale, depth=depth); smp = make_sampler(N, nodes)
    adam_train(net, smp, target, steps, B, M, lr0, warm, lr_end, 1000 * seed + n)
    r0 = evaluate(net, n, name, cardfn, nodes, smp, N); r = dict(r0)
    if lbfgs:
        lbfgs_polish(net, smp, target, nA, MLB, lbfgs, 1000 * seed + n); r = evaluate(net, n, name, cardfn, nodes, smp, N); r["eps_box_adam"] = r0["eps_box"]
    return r
