"""System A: electromechanical harvester, model (M) of P05 (Section 2 of the paper).

Equilibria of the deterministic part (c1 = c2 = 0, no forcing) solve (k1-c1)x - k3 x^3 + k5 x^5 = 0.
"""
import numpy as np
import sdde

# P05 'True' parameters (Tables 1-5): 2D = sig^2 = 0.02
P05 = dict(beta=0.1, k1=1.0, k3=4.5, k5=3.5, kap=0.3, th=0.2, d1=1.0, d2=1.0, mu1=0.05, mu2=0.02,
           c1=0.1, c2=0.01, tau1=0.1, tau2=0.01, sig=float(np.sqrt(0.02)), A=0.0, w=1.0, x0=1.0, y0=0.0)
# Informative regimes (Section 6.1 of the paper, A1): chosen with Proposition 5 / Fisher bounds, not by P05
INFO_A1 = dict(P05, c1=0.4, c2=-0.3, tau1=0.5, tau2=0.205, sig=1.0, beta=0.5)
INFO_A1b = dict(P05, c1=0.3, c2=-0.2, tau1=0.2, tau2=0.05, sig=1.0, beta=0.5)
# Stronger-gain informative regime used for the comparisons (sd(tau1) ~ 2/(|c1| sqrt(T tau1)) ~ 3.3/sqrt(T))
INFO_A2 = dict(P05, c1=0.6, c2=-0.4, tau1=1.0, tau2=0.4, sig=1.0, beta=0.5)
# 'Easy' linear-in-X^3 harvester used in tests (single well, strongly identified)
# Regime A1'' of Section 6.3 of the paper (regime A1' with sigma^2 = 0.5): informative, well switching (~450 switches per 5e3 time units)
A1pp = dict(P05, c1=0.4, c2=-0.3, tau1=1.0, tau2=0.2, sig=float(np.sqrt(0.5)), x0=1.0)
EASY = dict(beta=0.3, k1=2.0, k3=0.0, k5=0.0, kap=0.0, th=0.0, c1=1.0, c2=-0.5, tau1=1.5, tau2=0.6,
            sig=1.0, x0=0.0, y0=0.0)


def equilibria(p):
    """Real roots x of (k1-c1)x - k3 x^3 + k5 x^5 = 0 (deterministic equilibria of the (X,Y) part)."""
    q = sdde.full_params(p)
    a, b, c = q['k1'] - q['c1'], q['k3'], q['k5']
    roots = np.roots([c, 0, -b, 0, a, 0])
    return np.sort(roots[np.abs(roots.imag) < 1e-10].real)


def simulate(p=None, h=1e-3, T=100.0, sub=5, seed=0, **kw):
    return sdde.simulate(P05 if p is None else p, h, T, sub=sub, seed=seed, **kw)


def true_vector(p, names=('beta', 'k1', 'k3', 'k5', 'kap', 'th', 'c1', 'c2')):
    q = sdde.full_params(p)
    return np.array([q[k] for k in names])
