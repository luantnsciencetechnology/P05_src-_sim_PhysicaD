"""Duffing oscillator with two delays (supplementary system): model (M) without V, I and k5.
Sign convention of P05: drift contains -k1 X + k3 X^3, so a hardening spring has k3 < 0."""
import sdde


def params(beta=0.4, k1=1.0, k3=-0.2, c1=0.3, c2=-0.3, tau1=0.4, tau2=0.15, sig=0.5, A=0.0, w=1.0, **kw):
    p = dict(beta=beta, k1=k1, k3=k3, k5=0.0, kap=0.0, th=0.0, c1=c1, c2=c2, tau1=tau1,
             tau2=tau2, sig=sig, A=A, w=w, x0=0.0, y0=0.0)
    p.update(kw)
    return p


def simulate(p=None, h=1e-3, T=500.0, sub=5, seed=0, **kw):
    return sdde.simulate(params() if p is None else p, h, T, sub=sub, seed=seed, **kw)
