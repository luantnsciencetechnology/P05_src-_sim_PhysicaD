"""DESPR: Delay-Embedded Sparse Profile Regression (Section 5 of the paper).

Data: (X, Y[, V, I]) sampled at step Delta (observation scheme O2).  Euler quasi-likelihood regression
    (Y_{k+1}-Y_k)/Delta  =  Theta(X_k,...) xi + c1 X(t_k - tau1) + c2 Y(t_k - tau2) + noise,
delayed columns by linear interpolation.  For fixed (tau1, tau2) the problem is linear in (xi, c1, c2); the profile
RSS(tau1, tau2) is minimised on a grid of step <= Delta and then refined by zooming grids.  Sparse support is selected
by STLSQ.  Coefficient names follow P05's sign convention:  drift = -beta Y - k1 X + k3 X^3 - k5 X^5 - kap V - th I + ...
Because tau_i > 0, the delayed columns are F_{t_k}-measurable: the regression is a martingale problem (no endogeneity).
"""
import numpy as np
from scipy.stats import chi2

# term -> (sign relating coefficient to P05 parameter, name)
TERM_SIGN = {'Y': -1, 'X': -1, 'X2': 1, 'X3': 1, 'X4': 1, 'X5': -1, 'V': -1, 'I': -1, '1': 1}
TERM_NAME = {'Y': 'beta', 'X': 'k1', 'X3': 'k3', 'X5': 'k5', 'V': 'kap', 'I': 'th'}


def make_dictionary(X, Y, V=None, I=None, terms=('Y', 'X', 'X3', 'X5', 'V', 'I')):
    cols = []
    for t in terms:
        if t == 'Y':
            cols.append(Y)
        elif t == 'V':
            cols.append(V)
        elif t == 'I':
            cols.append(I)
        elif t == '1':
            cols.append(np.ones_like(X))
        elif t.startswith('X'):
            cols.append(X ** (1 if t == 'X' else int(t[1:])))
        else:
            raise ValueError(t)
    return np.column_stack(cols)


def lag_column(a, tau, Delta, ks):
    """a(t_k - tau) by linear interpolation for index array ks (requires ks - tau/Delta - 1 >= 0)."""
    s = tau / Delta
    i = int(np.floor(s))
    f = s - i
    return (1 - f) * a[ks - i] + f * a[ks - i - 1]


class _Design:
    def __init__(self, X, Y, V, I, Delta, terms, tau_max):
        self.X, self.Y, self.Delta = X, Y, Delta
        self.k0 = int(np.ceil(tau_max / Delta)) + 2
        n = len(X)
        self.ks = np.arange(self.k0, n - 1)
        self.B = make_dictionary(X, Y, V, I, terms)[self.ks]
        self.y = (Y[self.ks + 1] - Y[self.ks]) / Delta
        self.N = len(self.ks)

    def delayed(self, tau, which):
        return lag_column(self.X if which == 'X' else self.Y, tau, self.Delta, self.ks)


def _solve_blocks(BtB, Bty, yty, BtD, DtD, Dty):
    """Batched normal-equation solve for several delay column sets. Shapes: BtD (m,p,d), DtD (m,d,d), Dty (m,d)."""
    m, p, d = BtD.shape
    A = np.zeros((m, p + d, p + d))
    A[:, :p, :p] = BtB
    A[:, :p, p:] = BtD
    A[:, p:, :p] = BtD.transpose(0, 2, 1)
    A[:, p:, p:] = DtD
    r = np.concatenate([np.broadcast_to(Bty, (m, p)), Dty], axis=1)
    A = A + 1e-12 * np.eye(p + d)[None] * np.trace(BtB) / p
    sol = np.linalg.solve(A, r[..., None])[..., 0]
    rss = yty - np.einsum('mi,mi->m', sol, r)
    return sol, rss


def profile_grid(X, Y, V, I, Delta, tau1_grid=None, tau2_grid=None, terms=('Y', 'X', 'X3', 'X5', 'V', 'I'),
                 chunk=60000):
    """RSS on the grid tau1_grid x tau2_grid. A None grid means that delay is absent. Returns RSS array (n1, n2)."""
    t1 = np.atleast_1d(tau1_grid) if tau1_grid is not None else np.array([])
    t2 = np.atleast_1d(tau2_grid) if tau2_grid is not None else np.array([])
    tau_max = max([0.0] + list(t1) + list(t2))
    D = _Design(X, Y, V, I, Delta, terms, tau_max)
    p = D.B.shape[1]
    n1, n2 = len(t1), len(t2)
    BtB = np.zeros((p, p)); Bty = np.zeros(p); yty = 0.0
    BD1 = np.zeros((p, n1)); BD2 = np.zeros((p, n2)); D11 = np.zeros((n1, n1)); D22 = np.zeros((n2, n2))
    D12 = np.zeros((n1, n2)); D1y = np.zeros(n1); D2y = np.zeros(n2)
    for s in range(0, D.N, chunk):
        sl = slice(s, min(D.N, s + chunk)); ks = D.ks[sl]; B = D.B[sl]; y = D.y[sl]
        BtB += B.T @ B; Bty += B.T @ y; yty += y @ y
        C1 = np.column_stack([lag_column(X, t, Delta, ks) for t in t1]) if n1 else np.zeros((len(ks), 0))
        C2 = np.column_stack([lag_column(Y, t, Delta, ks) for t in t2]) if n2 else np.zeros((len(ks), 0))
        if n1:
            BD1 += B.T @ C1; D11 += C1.T @ C1; D1y += C1.T @ y
        if n2:
            BD2 += B.T @ C2; D22 += C2.T @ C2; D2y += C2.T @ y
        if n1 and n2:
            D12 += C1.T @ C2
    out = np.full((max(n1, 1), max(n2, 1)), np.nan)
    if n1 and n2:
        I1, I2 = np.meshgrid(np.arange(n1), np.arange(n2), indexing='ij')
        I1, I2 = I1.ravel(), I2.ravel()
        BtD = np.stack([BD1[:, I1], BD2[:, I2]], axis=2).transpose(1, 0, 2)  # (m,p,2)
        DtD = np.zeros((len(I1), 2, 2))
        DtD[:, 0, 0] = D11[I1, I1]; DtD[:, 1, 1] = D22[I2, I2]; DtD[:, 0, 1] = DtD[:, 1, 0] = D12[I1, I2]
        Dty = np.stack([D1y[I1], D2y[I2]], axis=1)
        _, rss = _solve_blocks(BtB, Bty, yty, BtD, DtD, Dty)
        out = rss.reshape(n1, n2)
    elif n1:
        BtD = BD1.T[:, :, None]; DtD = np.diag(D11)[:, None, None]; Dty = D1y[:, None]
        _, rss = _solve_blocks(BtB, Bty, yty, BtD, DtD, Dty); out = rss[:, None]
    elif n2:
        BtD = BD2.T[:, :, None]; DtD = np.diag(D22)[:, None, None]; Dty = D2y[:, None]
        _, rss = _solve_blocks(BtB, Bty, yty, BtD, DtD, Dty); out = rss[None, :]
    else:
        out = np.array([[yty - Bty @ np.linalg.solve(BtB, Bty)]])
    return out, D.N


def _fit_fixed(D, tau1, tau2, thresh_mask=None):
    cols = [D.B]
    if tau1 is not None:
        cols.append(D.delayed(tau1, 'X')[:, None])
    if tau2 is not None:
        cols.append(D.delayed(tau2, 'Y')[:, None])
    Z = np.hstack(cols)
    return Z


def stlsq(Z, y, lam=0.0, protect=(), max_iter=10):
    """Sequentially thresholded least squares on columns of Z (raw units). `protect`: column indices never removed."""
    active = np.ones(Z.shape[1], bool)
    xi = np.zeros(Z.shape[1])
    for _ in range(max_iter):
        xi[:] = 0
        xi[active] = np.linalg.lstsq(Z[:, active], y, rcond=None)[0]
        small = (np.abs(xi) < lam) & active
        small[list(protect)] = False
        if not small.any():
            break
        active &= ~small
        if not active.any():
            break
    return xi, active


def lam_rule(T, c=0.2):
    """lambda_T = c T^{-1/4}: lambda_T -> 0 and lambda_T sqrt(T) -> infinity."""
    return c * T ** -0.25


def despr(X, Y, V=None, I=None, Delta=1e-2, tau1_grid=None, tau2_grid=None,
          terms=('Y', 'X', 'X3', 'X5', 'V', 'I'), lam=0.0, refine=3, nzoom=11, ci_level=0.95):
    """Fit DESPR. tau{1,2}_grid: 1-D arrays of candidate delays (None: delay absent).
    Returns dict with tau1, tau2, coef (dict), se (dict), sigma2_qv, sigma2_res, profile (rss grid), ci_tau1, active."""
    X = np.asarray(X); Y = np.asarray(Y)
    V = None if V is None else np.asarray(V); I = None if I is None else np.asarray(I)
    rss, N = profile_grid(X, Y, V, I, Delta, tau1_grid, tau2_grid, terms)
    i, j = np.unravel_index(np.nanargmin(rss), rss.shape)
    t1 = None if tau1_grid is None else float(np.atleast_1d(tau1_grid)[i])
    t2 = None if tau2_grid is None else float(np.atleast_1d(tau2_grid)[j])
    g1 = None if tau1_grid is None else np.atleast_1d(tau1_grid)
    g2 = None if tau2_grid is None else np.atleast_1d(tau2_grid)
    tau_max = max([0.0] + ([g1.max()] if g1 is not None else []) + ([g2.max()] if g2 is not None else []))
    D = _Design(X, Y, V, I, Delta, terms, tau_max + Delta)

    def rss_at(a, b):
        Z = _fit_fixed(D, a, b)
        sol = np.linalg.lstsq(Z, D.y, rcond=None)[0]
        r = D.y - Z @ sol
        return r @ r

    # zooming refinement (coordinate-wise), local brackets +- one grid step
    step1 = None if g1 is None or len(g1) < 2 else np.median(np.diff(g1))
    step2 = None if g2 is None or len(g2) < 2 else np.median(np.diff(g2))
    for _ in range(refine):
        if t1 is not None and step1:
            cand = np.clip(np.linspace(t1 - step1, t1 + step1, nzoom), g1.min(), g1.max())
            t1 = float(cand[np.argmin([rss_at(c, t2) for c in cand])]); step1 /= (nzoom - 1) / 2
        if t2 is not None and step2:
            cand = np.clip(np.linspace(t2 - step2, t2 + step2, nzoom), max(g2.min(), 0), g2.max())
            t2 = float(cand[np.argmin([rss_at(t1, c) for c in cand])]); step2 /= (nzoom - 1) / 2
    Z = _fit_fixed(D, t1, t2)
    names = list(terms) + (['c1'] if t1 is not None else []) + (['c2'] if t2 is not None else [])
    nb = len(terms)
    protect = list(range(nb, Z.shape[1]))
    xi, active = stlsq(Z, D.y, lam=lam, protect=protect)
    res = D.y - Z @ xi
    T = N * Delta
    s2_res = float(res @ res * Delta / N)
    dY = np.diff(Y)
    s2_qv = float(dY @ dY / (len(dY) * Delta))
    cov = np.zeros((Z.shape[1],) * 2)
    Za = Z[:, active]
    cov_a = s2_res / Delta * np.linalg.inv(Za.T @ Za)
    cov[np.ix_(active, active)] = cov_a
    coef, se = {}, {}
    for n_, v, s_ in zip(names, xi, np.sqrt(np.diag(cov))):
        if n_ in ('c1', 'c2'):
            key, sg = n_, 1
        else:
            key, sg = TERM_NAME.get(n_, n_), TERM_SIGN[n_]
        coef[key] = sg * v
        se[key] = s_
    # profile-likelihood CI for tau1 (Euler quasi-likelihood: loglik = -Delta RSS /(2 sigma^2))
    ci1 = None
    if g1 is not None and len(g1) > 2:
        prof = np.nanmin(rss, axis=1) if (g2 is not None) else rss[:, 0]
        dev = (prof - np.nanmin(prof)) * Delta / s2_res
        ok = dev <= chi2.ppf(ci_level, 1)
        ci1 = (float(g1[ok].min()), float(g1[ok].max())) if ok.any() else None
    return dict(tau1=t1, tau2=t2, coef=coef, se=se, sigma2_qv=s2_qv, sigma2_res=s2_res, profile=rss,
                grid1=g1, grid2=g2, active=dict(zip(names, active.tolist())), ci_tau1=ci1, N=N, T=T,
                rss_min=float(res @ res))
