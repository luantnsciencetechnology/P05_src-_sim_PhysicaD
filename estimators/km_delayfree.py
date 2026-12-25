"""M2: delay-free Kramers-Moyal / SINDy-type regression (Boninsegna 2018; small-delay surrogate of Han 2024).
Regress (Y_{k+1}-Y_k)/Delta on a delay-free dictionary.  Under the true delayed model the pseudo-true parameters are
 (beta + c1 tau1 - c2, k1 - c1, ...) up to O(|c1| tau1^2 + |c2| tau2) (Theorem 3), so tau cannot be recovered."""
import numpy as np
from .despr import make_dictionary, TERM_SIGN, TERM_NAME


def km_delayfree(X, Y, V=None, I=None, Delta=1e-2, terms=('Y', 'X', 'X3', 'X5', 'V', 'I'), lam=0.0):
    B = make_dictionary(X, Y, V, I, terms)[:-1]
    y = np.diff(Y) / Delta
    xi = np.linalg.lstsq(B, y, rcond=None)[0]
    for _ in range(10):
        small = np.abs(xi) < lam
        if not small.any():
            break
        act = ~small
        xi = np.zeros(B.shape[1])
        if act.any():
            xi[act] = np.linalg.lstsq(B[:, act], y, rcond=None)[0]
    res = y - B @ xi
    coef = {TERM_NAME.get(t, t): TERM_SIGN[t] * v for t, v in zip(terms, xi)}
    return dict(coef=coef, sigma2_res=float(res @ res * Delta / len(y)))


def effective_params(p):
    """First-order Taylor (delay-free) effective parameters (k1 - c1, beta + c1 tau1 - c2)."""
    return dict(k1=p['k1'] - p['c1'], beta=p['beta'] + p['c1'] * p['tau1'] - p['c2'])
