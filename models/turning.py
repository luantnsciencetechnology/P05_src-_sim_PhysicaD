"""System B: 1-DOF nondimensional regenerative turning with delayed velocity damper (Section 6.4 of the paper).

  x'' + 2 zeta x' + x = k_c [x(t-tau1) - x(t)] + c2 x'(t-tau2) + A sin(w t) + sig xi(t)
with tau1 = 60/Omega (spindle period, nondimensionalised by omega_n) and k_c the cutting-force gain.
It is model (M) with k1 = 1 + k_c, c1 = k_c, beta = 2 zeta, k3 = k5 = kap = th = 0 (cubic term optional via k3).
Reference for the regenerative model: e.g. Insperger-Stepan semi-discretisation literature (not verified here).
"""
import numpy as np
import sdde


def params(zeta=0.1, kc=0.05, tau1=3.0, tau2=0.3, c2=-0.3, sig=0.1, A=0.0, w=1.0, k3=0.0, **kw):
    p = dict(beta=2 * zeta, k1=1.0 + kc, k3=k3, k5=0.0, kap=0.0, th=0.0, c1=kc, c2=c2, tau1=tau1, tau2=tau2,
             sig=sig, A=A, w=w, x0=0.0, y0=0.0)
    p.update(kw)
    return p


TURN_DEFAULT = params()


def tau1_from_spindle(Omega_rpm, omega_n_rad_s):
    """Delay in nondimensional time: tau1 = (60/Omega) * omega_n (Omega in rpm, omega_n in rad/s)."""
    return 60.0 / Omega_rpm * omega_n_rad_s


def simulate(p=None, h=2e-3, T=500.0, sub=5, seed=0, **kw):
    return sdde.simulate(TURN_DEFAULT if p is None else p, h, T, sub=sub, seed=seed, **kw)


# Regime B used in the Monte Carlo (e12/e13): zeta = 0.05, k_c = 0.3 (below the lobe: critical k_c is ~0.65 with the damper,
# ~0.46 without, for tau1 = 2.5), tau1 = 2.5 (spindle period in units of 1/omega_n), tau2 = 0.4, c2 = -0.2, sig = 0.2.
PARAMS_B = params(zeta=0.05, kc=0.3, tau1=2.5, tau2=0.4, c2=-0.2, sig=0.2)
