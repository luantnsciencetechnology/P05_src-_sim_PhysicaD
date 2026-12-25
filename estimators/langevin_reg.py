"""M3: simplified Langevin regression in the spirit of Callaham et al. (2021): binned Kramers-Moyal drift in the
Markov state (X, Y) + sparse regression (STLSQ with BIC along a lambda path).  SIMPLIFIED: no finite-time (Euler-bias)
correction and no stationary-FP cost; it is a delay-free, V/I-free baseline, not the authors' implementation."""
import numpy as np


def langevin_reg(X, Y, Delta, nb=25, terms=('Y', 'X', 'X2', 'X3', 'X4', 'X5'), lam_path=None):
    dY = np.diff(Y) / Delta
    x, y = X[:-1], Y[:-1]
    ex = np.quantile(x, [0.005, 0.995]); ey = np.quantile(y, [0.005, 0.995])
    ix = np.clip(((x - ex[0]) / (ex[1] - ex[0]) * nb).astype(int), 0, nb - 1)
    iy = np.clip(((y - ey[0]) / (ey[1] - ey[0]) * nb).astype(int), 0, nb - 1)
    key = ix * nb + iy
    cnt = np.bincount(key, minlength=nb * nb).astype(float)
    sm = np.bincount(key, weights=dY, minlength=nb * nb)
    ok = cnt >= 20
    mean = sm[ok] / cnt[ok]
    cx = np.bincount(key, weights=x, minlength=nb * nb)[ok] / cnt[ok]
    cy = np.bincount(key, weights=y, minlength=nb * nb)[ok] / cnt[ok]
    lib = {'Y': cy, 'X': cx}
    for j in range(2, 6):
        lib[f'X{j}'] = cx ** j
    Th = np.column_stack([lib[t] for t in terms])
    w = np.sqrt(cnt[ok])
    sig2 = np.var(np.diff(Y)) / Delta  # crude noise scale (QV incl. drift bias O(Delta))
    best = None
    lam_path = np.logspace(-3, 0.7, 25) if lam_path is None else lam_path
    for lam in lam_path:
        act = np.ones(Th.shape[1], bool); xi = np.zeros(Th.shape[1])
        for _ in range(10):
            xi[:] = 0
            if not act.any():
                break
            xi[act] = np.linalg.lstsq(Th[:, act] * w[:, None], mean * w, rcond=None)[0]
            small = (np.abs(xi) < lam) & act
            if not small.any():
                break
            act &= ~small
        rss = np.sum(w ** 2 * (mean - Th @ xi) ** 2) * Delta / sig2   # weighted: var(mean_b) = sig2/(Delta cnt_b)
        bic = rss + act.sum() * np.log(cnt[ok].sum())
        if best is None or bic < best[0]:
            best = (bic, xi.copy(), lam)
    xi = best[1]
    sign = {'Y': -1, 'X': -1, 'X2': 1, 'X3': 1, 'X4': 1, 'X5': -1}
    name = {'Y': 'beta', 'X': 'k1', 'X3': 'k3', 'X5': 'k5'}
    return dict(coef={name.get(t, t): sign[t] * v for t, v in zip(terms, xi)}, lam=best[2], bic=best[0])
