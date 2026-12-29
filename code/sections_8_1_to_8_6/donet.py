"""Minimal DeepONet (tanh MLP branch + tanh MLP trunk) with manual backprop and Adam, float64, NumPy only."""
import numpy as np

class MLP:
    def __init__(self, sizes, rng):
        self.W = [rng.standard_normal((a, b)) * np.sqrt(1.0 / a) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
    def forward(self, x):
        self.cache = [x]
        h = x
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = h @ W + b
            h = np.tanh(z) if i < len(self.W) - 1 else z
            self.cache.append(h)
        return h
    def backward(self, g):
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        for i in reversed(range(len(self.W))):
            if i < len(self.W) - 1:
                g = g * (1 - self.cache[i + 1] ** 2)
            gW[i] = self.cache[i].T @ g; gb[i] = g.sum(0)
            g = g @ self.W[i].T
        return gW, gb

class DeepONet:
    def __init__(self, N, q=32, H=64, seed=0):
        rng = np.random.default_rng(seed)
        self.branch = MLP([N, H, H, q], rng); self.trunk = MLP([1, H, H, q], rng); self.beta = np.zeros(1)
        self.params = lambda: self.branch.W + self.branch.b + self.trunk.W + self.trunk.b + [self.beta]
        self.m = [np.zeros_like(p) for p in self.params()]; self.v = [np.zeros_like(p) for p in self.params()]; self.t = 0
    def __call__(self, A, y):
        bo = self.branch.forward(A); to = self.trunk.forward(np.asarray(y)[:, None])
        self._bo, self._to = bo, to
        return bo @ to.T + self.beta
    def step(self, A, y, T, lr):
        O = self(A, y); R = O - T
        dO = 2 * R / R.size
        gbo = dO @ self._to; gto = dO.T @ self._bo
        gWb, gbb = self.branch.backward(gbo); gWt, gbt = self.trunk.backward(gto)
        grads = gWb + gbb + gWt + gbt + [np.array([dO.sum()])]
        self.t += 1
        for p, g, m, v in zip(self.params(), grads, self.m, self.v):
            m *= 0.9; m += 0.1 * g; v *= 0.999; v += 0.001 * g * g
            p -= lr * (m / (1 - 0.9 ** self.t)) / (np.sqrt(v / (1 - 0.999 ** self.t)) + 1e-8)
        return float((R ** 2).mean())

def train(net, sampler, target_fn, steps=4000, B=128, M=48, lr0=3e-3, seed=0, verbose=False):
    rng = np.random.default_rng(seed)
    for s in range(steps):
        lr = lr0 * (0.02 ** (s / steps))                     # exponential decay to 2% of lr0
        A = sampler(B, rng); y = np.cos(rng.uniform(0, np.pi, M))
        loss = net.step(A, y, target_fn(A, y), lr)
        if verbose and s % 500 == 0: print(s, loss)
    return net


class DeepONetCT:
    """DeepONet with a *Chebyshev trunk* (fixed basis T_0..T_{q-1}, as in POD-DeepONet-type variants) and a
    trained branch = linear skip + tanh MLP.  Only the branch is trained."""
    def __init__(self, N, q, H=128, seed=0, skip=True):
        rng = np.random.default_rng(seed)
        self.skip = skip      # skip=False freezes the linear skip connection at zero (pure tanh branch, ablation)
        self.q = q; self.mlp = MLP([N, H, H, q], rng); self.Wlin = np.zeros((N, q)); self.beta = np.zeros(1)
        self.params = lambda: self.mlp.W + self.mlp.b + [self.Wlin, self.beta]
        self.m = [np.zeros_like(p) for p in self.params()]; self.v = [np.zeros_like(p) for p in self.params()]; self.t = 0
    def trunk(self, y):
        return np.cos(np.arccos(np.clip(np.asarray(y), -1, 1))[:, None] * np.arange(self.q)[None, :])
    def __call__(self, A, y):
        self._A = A; bo = self.mlp.forward(A) + A @ self.Wlin; self._bo = bo; self._to = self.trunk(y)
        return bo @ self._to.T + self.beta
    def step(self, A, y, T, lr):
        O = self(A, y); R = O - T; dO = 2 * R / R.size
        gbo = dO @ self._to
        gW, gb = self.mlp.backward(gbo)
        grads = gW + gb + [A.T @ gbo if self.skip else np.zeros_like(self.Wlin), np.array([dO.sum()])]
        self.t += 1
        for p, g, m, v in zip(self.params(), grads, self.m, self.v):
            m *= 0.9; m += 0.1 * g; v *= 0.999; v += 0.001 * g * g
            p -= lr * (m / (1 - 0.9 ** self.t)) / (np.sqrt(v / (1 - 0.999 ** self.t)) + 1e-8)
        return float((R ** 2).mean())
