"""Euler-Maruyama for the SDDE model (M) with history phi: C kernel (ctypes) and pure-Python reference.

Model (M), P05 sign convention:
  dX = Y dt
  dY = [-beta Y - k1 X + k3 X^3 - k5 X^5 - kap V - th I + c1 X(t-tau1) + c2 Y(t-tau2) + A sin(w t)] dt + sig dB
  dV = (d1 Y - mu1 V) dt,  dI = (d2 Y - mu2 I) dt.
Simulation runs on a fine grid h and returns every `sub`-th sample (observation step Delta = sub*h).
"""
import ctypes
import os
import numpy as np

from . import _build

KEYS = ['beta', 'k1', 'k3', 'k5', 'kap', 'th', 'd1', 'mu1', 'd2', 'mu2', 'c1', 'c2',
        'tau1', 'tau2', 'sig', 'A', 'w', 'x0', 'y0', 'v0', 'i0']
DEFAULTS = dict(beta=0.0, k1=1.0, k3=0.0, k5=0.0, kap=0.0, th=0.0, d1=1.0, mu1=1.0, d2=1.0, mu2=1.0,
                c1=0.0, c2=0.0, tau1=0.1, tau2=0.01, sig=1.0, A=0.0, w=1.0, x0=0.0, y0=0.0, v0=0.0, i0=0.0)

_d = ctypes.POINTER(ctypes.c_double)
_lib = None
_tried = False


def _load():
    global _lib, _tried
    if _tried:
        return _lib
    _tried = True
    path = _build.build()
    if path is None:
        return None
    try:
        lib = ctypes.CDLL(path)
    except OSError:
        return None
    lib.sdde_path.argtypes = [_d, ctypes.c_double, ctypes.c_long, ctypes.c_int, ctypes.c_uint64,
                              _d, _d, _d, _d, _d, _d, _d, _d]
    lib.sdde_path.restype = ctypes.c_int
    lib.sdde_gram.argtypes = [_d, ctypes.c_double, ctypes.c_long, ctypes.c_long, ctypes.c_int, ctypes.c_uint64, _d]
    lib.sdde_gram.restype = ctypes.c_int
    _lib = lib
    return lib


def have_c():
    return _load() is not None


def full_params(p):
    q = dict(DEFAULTS)
    q.update(p)
    return q


def pvec(p):
    q = full_params(p)
    return np.array([q[k] for k in KEYS], dtype=float)


def _ptr(a):
    return None if a is None else a.ctypes.data_as(_d)


def history_arrays(p, h, phi=None):
    """History arrays (hx, hy) of length M+1 at times -M h .. 0 from phi(t)->(x,y) (default constant x0,y0)."""
    q = full_params(p)
    M = max(int(round(q['tau1'] / h)), int(round(q['tau2'] / h)))
    t = -h * np.arange(M, -1, -1)
    if phi is None:
        return np.full(M + 1, q['x0']), np.full(M + 1, q['y0'])
    hx = np.empty(M + 1)
    hy = np.empty(M + 1)
    for i, ti in enumerate(t):
        hx[i], hy[i] = phi(ti)
    return hx, hy


def simulate_c(p, h, T, sub=1, seed=0, dB=None, phi=None):
    """C kernel. Returns dict X,Y,V,I (length n/sub+1), dW (length n/sub), t."""
    lib = _load()
    if lib is None:
        raise RuntimeError("C kernel unavailable")
    q = full_params(p)
    n = int(round(T / h))
    n -= n % sub
    m = n // sub
    pv = pvec(q)
    hx = hy = None
    if phi is not None:
        hx, hy = history_arrays(q, h, phi)
        pv[KEYS.index('x0')], pv[KEYS.index('y0')] = hx[-1], hy[-1]
    out = [np.zeros(m + 1) for _ in range(4)] + [np.zeros(max(m, 1))]
    if dB is not None:
        dB = np.ascontiguousarray(dB, dtype=float)
        assert len(dB) >= n
    r = lib.sdde_path(_ptr(pv), h, n, sub, int(seed) & 0xFFFFFFFFFFFFFFFF, _ptr(dB), _ptr(hx), _ptr(hy),
                      *[_ptr(a) for a in out])
    if r != 0:
        raise RuntimeError("blow-up in SDDE simulation")
    return dict(X=out[0], Y=out[1], V=out[2], I=out[3], dW=out[4][:m], t=np.arange(m + 1) * h * sub,
                h=h, Delta=h * sub)


def simulate_py(p, h, T, dB, sub=1, phi=None):
    """Pure-Python reference with externally supplied increments dB (already sig*sqrt(h)*N(0,1))."""
    q = full_params(p)
    n = int(round(T / h))
    n -= n % sub
    m1 = int(round(q['tau1'] / h))
    m2 = int(round(q['tau2'] / h))
    M = max(m1, m2)
    hx, hy = history_arrays(q, h, phi)
    X = np.empty(M + 1 + n)
    Y = np.empty(M + 1 + n)
    V = np.empty(n + 1)
    I = np.empty(n + 1)
    X[:M + 1], Y[:M + 1] = hx, hy
    V[0], I[0] = q['v0'], q['i0']
    for k in range(n):
        j = M + k
        x, y = X[j], Y[j]
        xd, yd = X[j - m1], Y[j - m2]
        t = k * h
        dr = (-q['beta'] * y - q['k1'] * x + q['k3'] * x ** 3 - q['k5'] * x ** 5 - q['kap'] * V[k] - q['th'] * I[k]
              + q['c1'] * xd + q['c2'] * yd + q['A'] * np.sin(q['w'] * t))
        X[j + 1] = x + h * y
        Y[j + 1] = y + h * dr + dB[k]
        V[k + 1] = V[k] + h * (q['d1'] * y - q['mu1'] * V[k])
        I[k + 1] = I[k] + h * (q['d2'] * y - q['mu2'] * I[k])
    idx = np.arange(0, n + 1, sub)
    Xs, Ys = X[M:][idx], Y[M:][idx]
    cs = np.concatenate([[0.0], np.cumsum(dB[:n])])[idx]
    return dict(X=Xs, Y=Ys, V=V[idx], I=I[idx], dW=np.diff(cs), t=idx * h, h=h, Delta=h * sub)


def gaussian_increments(p, h, T, seed=0):
    q = full_params(p)
    n = int(round(T / h))
    return q['sig'] * np.sqrt(h) * np.random.default_rng(seed).standard_normal(n)


def simulate(p, h, T, sub=1, seed=0, phi=None, force_python=False):
    """Simulate with the C kernel if available, otherwise the Python reference (same law, different RNG)."""
    if not force_python and have_c():
        return simulate_c(p, h, T, sub=sub, seed=seed, phi=phi)
    return simulate_py(p, h, T, gaussian_increments(p, h, T, seed), sub=sub, phi=phi)


def gram(p, h, T, burn, sub, seed):
    """13x13 Gram matrix of regressors (see sdde.c), time average NOT normalised (sum over samples)."""
    lib = _load()
    if lib is None:
        raise RuntimeError("C kernel unavailable (gram needs it)")
    G = np.zeros(169)
    pv = pvec(p)
    r = lib.sdde_gram(_ptr(pv), h, int(round((T + burn) / h)), int(round(burn / h)), sub, int(seed), _ptr(G))
    if r != 0:
        raise RuntimeError("blow-up in gram")
    return G.reshape(13, 13)
