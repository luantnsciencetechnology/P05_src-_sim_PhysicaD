"""Girsanov Fisher information for continuous observation (O1):  I = sigma^-2 E_pi[ grad b grad b^T ] per unit time,
CR bound  sd(theta_j) >= (T I^-1_jj)^{1/2}.  Gradient columns of the drift b w.r.t. regular parameters:
 beta: -Y, k1: -X, k3: +X^3, k5: -X^5, kap: -V, th: -I, c1: X(t-tau1), c2: Y(t-tau2), tau1: -c1 Y(t-tau1)
(tau2 is NOT a regular parameter: Y(t-tau2) is not differentiable in tau2; its error is O(1/T), see Theorem 4 iii).
Closed forms (Section 5.4 of the paper): partial information of tau1 with all gains unknown is
 c1^2 tau1 psi(r),  psi(0+) = 1/4  =>  sd(tau1) ~ 2/(|c1| sqrt(T tau1)),  r = tau2/tau1;  c1,c2 known: sd = 1/(|c1| sqrt(T tau1)).
"""
import numpy as np
import sdde
from estimators.despr import lag_column

# column index in the 13-column Gram matrix of sdde.c: [Y,X,X2,X3,X4,X5,V,I,Xd1,Yd2,Yd1,1,dY/Delta]
GRAM_COL = dict(beta=0, k1=1, k3=3, k5=5, kap=6, th=7, c1=8, c2=9, tau1=10)


def fisher_from_gram(G, p, unknown):
    """Per-unit-time information matrix from the (unnormalised) Gram matrix (sdde.gram), parameter order = unknown."""
    q = sdde.full_params(p)
    G = G / G[11, 11]
    idx = [GRAM_COL[u] for u in unknown]
    Gs = G[np.ix_(idx, idx)].copy()
    if 'tau1' in unknown:
        j = unknown.index('tau1')
        Gs[j, :] *= q['c1']
        Gs[:, j] *= q['c1']
    return Gs / q['sig'] ** 2


def fisher_gram(p, unknown, T=2e4, h=2e-4, sub=5, burn=200.0, seed=1):
    G = sdde.gram(p, h, T, burn, sub, seed)
    return fisher_from_gram(G, p, unknown), G


def fisher_from_path(sim, p, unknown):
    """Per-unit-time information matrix from one sampled path (delays by linear interpolation)."""
    q = sdde.full_params(p)
    D = sim['Delta']
    X, Y, V, I = sim['X'], sim['Y'], sim['V'], sim['I']
    k0 = int(np.ceil(max(q['tau1'], q['tau2']) / D)) + 2
    ks = np.arange(k0, len(X) - 1)
    col = dict(beta=Y[ks], k1=X[ks], k3=X[ks] ** 3, k5=X[ks] ** 5, kap=V[ks], th=I[ks],
               c1=lag_column(X, q['tau1'], D, ks), c2=lag_column(Y, q['tau2'], D, ks),
               tau1=q['c1'] * lag_column(Y, q['tau1'], D, ks))
    Z = np.column_stack([col[u] for u in unknown])
    return Z.T @ Z / len(ks) / q['sig'] ** 2


def cr_sd(I, T):
    """Cramer-Rao standard deviations for observation length T."""
    return np.sqrt(np.diag(np.linalg.inv(I)) / T)


def partial_info(I, j):
    """iota_j = 1/(I^-1)_jj."""
    return 1.0 / np.linalg.inv(I)[j, j]


def psi(r):
    return 1 - (0.25 - 2 * r / 3 + r ** 2 / 2) / (1 / 3 - r + r ** 2 - r ** 3 / 4)


def chi_c2(r, tau1_known=False):
    return 1 - 3 * r * (1 - r / 2) ** 2 if tau1_known else 1 - 4 * r + 6 * r ** 2 - 3 * r ** 3


def sd_tau1_rule(T, c1, tau1, tau2=None, gains_known=True):
    """Small-delay prediction of sd(tau1_hat). gains_known: 1/(|c1| sqrt(T tau1)); otherwise 1/sqrt(T c1^2 tau1 psi(r))."""
    if gains_known:
        return 1.0 / (abs(c1) * np.sqrt(T * tau1))
    r = (0.0 if tau2 is None else tau2) / tau1
    return 1.0 / np.sqrt(T * c1 ** 2 * tau1 * psi(r))


def t_min(c1, tau1, eps, gains_known=True, tau2=None):
    """Smallest T with predicted sd(tau1_hat) <= eps. gains unknown: 1/(c1^2 tau1 psi(r) eps^2) (~ 4/(c1^2 tau1 eps^2))."""
    if gains_known:
        return 1.0 / (c1 ** 2 * tau1 * eps ** 2)
    r = (0.0 if tau2 is None else tau2) / tau1
    return 1.0 / (c1 ** 2 * tau1 * psi(r) * eps ** 2)


def rmse_tau2_scale(T, c2):
    """Non-regular rate for tau2: RMSE ~ sqrt(26)/(c2^2 T) (linear Gaussian one-parameter MLE, [S]/[H] for model (M))."""
    return np.sqrt(26.0) / (c2 ** 2 * T)
