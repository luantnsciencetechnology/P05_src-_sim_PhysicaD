"""Reproduction of the Laplace-Taylor identification of P05 (Zhang-Shi-Zhang-Jin, AML 184 (2027) 110111), Eqs. (24)-(28).

Regression  P q = F,  F = P_W + P_f,  with iterated integrals J f = int_0^t f and columns (Eq. (25))
  P1 = 6 J^2 X - 6 J(tX) + t^2 X,  P2 = 2 J^3 X - 4 J^2(tX) + J(t^2 X),  P3 = J^3(t^2 X),
  P4 = J^3(t^2 X^3), P5 = J^3(t^2 X^5), P6 = -2 J^3(tX) + J^2(t^2 X), P7 = J^3(t^2 V), P8 = J^3(t^2 I),
  P_W = J^3(t^2 W) (W dt = sig dB, UNOBSERVABLE), P_f = J^3(t^2 f).
Coefficient vector (Eq. (26)):  q = (a, b, k1-c1, -k3, k5, beta + c1 tau1 - c2, kap, th),
  a = c1 tau1^3/6 - c2 tau2^2/2,  b = 1 - c1 tau1^2/2 + c2 tau2.
Variants:  oracle=True uses the true noise path P_W (not available in practice);  oracle=False is the feasible
version (P_W omitted), which is the only one an experimenter can compute.  Data model: sdde with forcing A sin(w t).
"""
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq

QNAMES = ['a', 'b', 'k1-c1', '-k3', 'k5', 'beta+c1*tau1-c2', 'kap', 'th']


def J(f, t, k=1):
    for _ in range(k):
        f = cumulative_trapezoid(f, t, axis=0, initial=0)
    return f


def columns(t, X, V, I):
    T = t
    P1 = 6 * J(X, t, 2) - 6 * J(T * X, t) + T ** 2 * X
    P2 = 2 * J(X, t, 3) - 4 * J(T * X, t, 2) + J(T ** 2 * X, t)
    P3 = J(T ** 2 * X, t, 3)
    P4 = J(T ** 2 * X ** 3, t, 3)
    P5 = J(T ** 2 * X ** 5, t, 3)
    P6 = -2 * J(T * X, t, 3) + J(T ** 2 * X, t, 2)
    P7 = J(T ** 2 * V, t, 3)
    P8 = J(T ** 2 * I, t, 3)
    return np.column_stack([P1, P2, P3, P4, P5, P6, P7, P8])


def noise_column(t, dW):
    """P_W = J^3(t^2 W) with W dt = dW increments (dW = sig*dB per step): P_W = J^2( int_0^t u^2 dW(u) )."""
    first = np.concatenate([[0.0], np.cumsum(t[:-1] ** 2 * dW)])
    return J(first, t, 2)


def force_column(t, A, w):
    return J(A * np.sin(w * t) * t ** 2, t, 3)


def q_true(p):
    c1, c2, t1, t2 = p['c1'], p['c2'], p['tau1'], p['tau2']
    return np.array([c1 * t1 ** 3 / 6 - c2 * t2 ** 2 / 2, 1 - c1 * t1 ** 2 / 2 + c2 * t2, p['k1'] - c1, -p['k3'],
                     p['k5'], p['beta'] + c1 * t1 - c2, p['kap'], p['th']])


def delays_from_q(a, b, c1, c2, tau1_ref=None):
    """Solve a = c1 t1^3/6 - c2 t2^2/2, b = 1 - c1 t1^2/2 + c2 t2 for (tau1, tau2) with c1,c2 KNOWN (as P05 implicitly does).
    Returns all real positive roots as list of (tau1, tau2); the root closest to tau1_ref is first if given."""
    g = lambda t1: c1 * t1 ** 3 / 6 - c2 * ((b - 1 + c1 * t1 ** 2 / 2) / c2) ** 2 / 2 - a
    grid = np.linspace(1e-4, 1.0, 4001)
    gv = g(grid)
    roots = []
    for i in range(len(grid) - 1):
        if np.isfinite(gv[i]) and np.isfinite(gv[i + 1]) and gv[i] * gv[i + 1] < 0:
            r = brentq(g, grid[i], grid[i + 1])
            t2 = (b - 1 + c1 * r ** 2 / 2) / c2
            roots.append((r, t2))
    if tau1_ref is not None:
        roots.sort(key=lambda z: abs(z[0] - tau1_ref))
    return roots


def laplace_fit(sim, p, oracle=False, t0_frac=0.01, step=10, scale_columns=True):
    """Fit q by OLS on the P05 regression. `sim` = sdde.simulate output with sub=1 (needs dW for oracle).
    The known forcing f = A sin(w t) is taken from p. Returns q_hat (8,) and dict with delay roots."""
    t = sim['t']
    P = columns(t, sim['X'], sim['V'], sim['I'])
    F = force_column(t, p.get('A', 0.0), p.get('w', 1.0))
    if oracle:
        F = F + noise_column(t, sim['dW'])
    k0 = max(int(t0_frac * len(t)), step)
    sl = slice(k0, None, step)
    A, b = P[sl], F[sl]
    sc = np.abs(A).max(0) + 1e-300 if scale_columns else np.ones(A.shape[1])
    q = np.linalg.lstsq(A / sc, b, rcond=None)[0] / sc
    roots = delays_from_q(q[0], q[1], p['c1'], p['c2'], p['tau1'])
    return q, dict(roots=roots)
