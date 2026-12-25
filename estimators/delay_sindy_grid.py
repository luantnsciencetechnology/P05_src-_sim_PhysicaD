"""M5: delay-SINDy with a grid scan of ONE common delay tau (Bozzo et al. 2024 / Breda et al. arXiv:2508.03040 style):
dictionary = delay-free terms + {X(t-tau), Y(t-tau)}; scan tau, keep the minimiser of RSS (optionally BIC after STLSQ).
Differs from DESPR: one shared delay for both variables, no separate profile in (tau1, tau2)."""
import numpy as np
from .despr import make_dictionary, lag_column, stlsq, TERM_SIGN, TERM_NAME


def delay_sindy_grid(X, Y, V=None, I=None, Delta=1e-2, tau_grid=np.arange(0.05, 2, 0.05),
                     terms=('Y', 'X', 'X3', 'X5', 'V', 'I'), lam=0.0):
    k0 = int(np.ceil(max(tau_grid) / Delta)) + 2
    ks = np.arange(k0, len(X) - 1)
    B = make_dictionary(X, Y, V, I, terms)[ks]
    y = (Y[ks + 1] - Y[ks]) / Delta
    rss = []
    for tau in tau_grid:
        Z = np.column_stack([B, lag_column(X, tau, Delta, ks), lag_column(Y, tau, Delta, ks)])
        s = np.linalg.lstsq(Z, y, rcond=None)[0]
        r = y - Z @ s
        rss.append(r @ r)
    rss = np.array(rss)
    j = int(np.argmin(rss)); tau = float(tau_grid[j])
    Z = np.column_stack([B, lag_column(X, tau, Delta, ks), lag_column(Y, tau, Delta, ks)])
    xi, act = stlsq(Z, y, lam=lam)
    names = list(terms) + ['c1(X_tau)', 'c2(Y_tau)']
    coef = {(TERM_NAME.get(n, n)): (TERM_SIGN.get(n, 1) * v) for n, v in zip(names, xi)}
    return dict(tau=tau, coef=coef, rss=rss, grid=np.asarray(tau_grid), active=dict(zip(names, act.tolist())))
