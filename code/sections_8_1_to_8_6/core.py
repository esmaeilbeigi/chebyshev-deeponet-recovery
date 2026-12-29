"""Core numerical tools: Chebyshev interpolation encoder and discrete de la Vallee-Poussin (VP) encoder."""
import numpy as np

# ---------- interpolatory encoder: n+1 Chebyshev points of the first kind ----------
def cheb1_nodes(n):
    j = np.arange(n + 1)
    return np.cos((2 * j + 1) * np.pi / (2 * (n + 1)))

def bary_weights_cheb1(n):
    j = np.arange(n + 1)
    return (-1.0) ** j * np.sin((2 * j + 1) * np.pi / (2 * (n + 1)))

def interp_cardinal_matrix(n, y):
    """L[i,j] = l_j(y_i), Lagrange cardinal functions at Chebyshev points (barycentric)."""
    x = cheb1_nodes(n); w = bary_weights_cheb1(n)
    y = np.asarray(y, float)
    diff = y[:, None] - x[None, :]
    exact = np.isclose(diff, 0.0, atol=1e-15)
    diff[exact] = 1.0
    tmp = w[None, :] / diff
    L = tmp / tmp.sum(axis=1, keepdims=True)
    rows = np.where(exact.any(axis=1))[0]
    for r in rows:
        L[r, :] = 0.0; L[r, np.where(exact[r])[0][0]] = 1.0
    return L

# ---------- stable encoder: discrete de la Vallee-Poussin at 2n+1 Chebyshev-Lobatto points ----------
def lobatto_nodes(n):
    return np.cos(np.arange(2 * n + 1) * np.pi / (2 * n))

def vp_kernel(t, n, dtype=float):
    t = np.asarray(t, dtype)
    s = np.sin(t / 2.0)
    out = np.empty_like(t)
    small = np.abs(s) < 1e-12
    # limit t->0 : V_n(0) = 3n
    out[small] = 3.0 * n
    out[~small] = np.sin(1.5 * n * t[~small]) * np.sin(0.5 * n * t[~small]) / (n * s[~small] ** 2)   # = (cos nt - cos 2nt)/(2 n sin^2(t/2)), cancellation-free
    return out

def vp_cardinal_matrix(n, y, dtype=float):
    """L[i,k] = ell_k(y_i) for E_n f = sum_k f(x_k) ell_k, x_k Lobatto nodes (k=0..2n).
    dtype=np.longdouble gives an extended-precision evaluation (used only to check rounding effects)."""
    y = np.clip(np.asarray(y, dtype), -1, 1)
    th = np.arccos(y)
    PI = np.arccos(np.array(-1, dtype=dtype))
    N = 4 * n
    L = np.zeros((len(y), 2 * n + 1), dtype=dtype)
    for k in range(2 * n + 1):
        thk = PI * k / (2 * n)
        if k == 0 or k == 2 * n:
            L[:, k] = vp_kernel(th - thk, n, dtype) / N
        else:
            L[:, k] = (vp_kernel(th - thk, n, dtype) + vp_kernel(th + thk, n, dtype)) / N
    return L

def lebesgue_function(Lmat):
    return np.abs(Lmat).sum(axis=1)

# ---------- helpers ----------
def cheb_coeffs_of_function(f, deg=2048):
    """Chebyshev coefficients via DCT at Chebyshev points of 1st kind (high degree reference)."""
    from numpy.polynomial import chebyshev as C
    x = np.cos((2 * np.arange(deg + 1) + 1) * np.pi / (2 * (deg + 1)))
    return C.chebfit(x, f(x), deg) if False else _dct_coeffs(f(x))

def _dct_coeffs(fx):
    from scipy.fft import dct
    N = len(fx)
    c = dct(fx, type=2) / N
    c[0] *= 0.5
    return c   # f ~ sum c_k T_k

def best_approx_error_proxy(f, n, deg=4096):
    """e_n(f) proxy: tail of Chebyshev series (upper bound within factor ~ log of best error; standard proxy)."""
    c = cheb_coeffs_of_function(f, deg)
    return np.abs(c[n + 1:]).sum()

def worst_case_input_interp(n, ygrid):
    """Piecewise-linear u_n, ||u_n||=1, with sup|I_n u_n| = Lambda_n (attained at maximiser y* of Lebesgue function)."""
    L = interp_cardinal_matrix(n, ygrid)
    lam = lebesgue_function(L)
    istar = int(np.argmax(lam))
    signs = np.sign(L[istar, :]); signs[signs == 0] = 1.0
    return signs, ygrid[istar], lam[istar]

def pw_linear(signs, nodes):
    order = np.argsort(nodes)
    xs, vs = nodes[order], signs[order]
    return lambda y: np.interp(y, xs, vs)

def worst_case_input_vp(n, ygrid):
    """Sign pattern of the VP cardinal functions at a maximiser y* of the Lebesgue function.
    The Lebesgue function of E_n is (numerically) constant = 3/2 at every even-indexed Lobatto node, so the maximiser
    is not unique; to avoid depending on rounding noise we pick, among the tied *nodes*, the one with smallest |y|."""
    L = vp_cardinal_matrix(n, ygrid)
    lam = lebesgue_function(L)
    xn = lobatto_nodes(n)
    lam_n = lebesgue_function(vp_cardinal_matrix(n, xn))
    top = max(lam.max(), lam_n.max())
    tied = np.where(lam_n > top - 1e-9)[0]
    j = tied[np.argmin(np.abs(xn[tied]))]
    ystar = xn[j]
    row = vp_cardinal_matrix(n, np.array([ystar]))[0]
    signs = np.sign(row); signs[signs == 0] = 1.0
    return signs, ystar, np.abs(row).sum()

def spike_input(nodes, signs, y0, val):
    """Piecewise-linear u with u(nodes)=signs, |u|<=1, and the extra value u(y0)=val (y0 not a node).
    The network/encoder only sees the node values, so this changes nothing for them, but it makes the
    error at y0 as large as the unit ball allows: sup_u ||E_n u - u|| = ||E_n|| + 1 (supremum, approached as y0 -> node)."""
    xs = np.append(nodes, y0); vs = np.append(signs, val)
    order = np.argsort(xs)
    xs, vs = xs[order], vs[order]
    return lambda y: np.interp(y, xs, vs)
