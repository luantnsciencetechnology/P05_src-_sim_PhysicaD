"""F3: Taylor remainders R1 = X(t-tau)-X(t)+tau Y(t) (variance ~ sigma^2 tau^3/3), R2 = Y(t-tau)-Y(t) (~ sigma^2 tau),
and the O(h) Euler bias of the s^3 coefficient a-hat of the P05 Laplace regression (deterministic data, trapezoid quadrature)."""
from common import *
import sdde
from estimators import p05_laplace as L
from models import harvester


def remainders(p, T, h, taus, seed):
    r = sdde.simulate(p, h, T, sub=1, seed=seed)
    X, Y = r['X'][int(20 / h):], r['Y'][int(20 / h):]
    v1, v2 = [], []
    for tau in taus:
        m = int(round(tau / h))
        v1.append(np.mean((X[:-m] - X[m:] + tau * Y[m:]) ** 2)); v2.append(np.mean((Y[:-m] - Y[m:]) ** 2))
    return np.array(v1), np.array(v2)


def main(quick, seed=0):
    taus = np.array([0.004, 0.008, 0.016, 0.032, 0.064])
    T = 100.0 if quick else 600.0
    systems = {"test (beta=.5, sig=1)": dict(beta=0.5, k1=1.0, sig=1.0, x0=0, y0=0),
               "P05": dict(harvester.P05, x0=1.0)}
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
    out = {}
    with Timer():
        for (nm, p), col in zip(systems.items(), (C['blue'], C['orange'])):
            v1, v2 = remainders(p, T, 2e-4, taus, seed)
            s2 = sdde.full_params(p)['sig'] ** 2
            ax[0].loglog(taus, v1 / (s2 * taus ** 3 / 3), 'o-', color=col, label=nm)
            ax[1].loglog(taus, v2 / (s2 * taus), 's-', color=col, label=nm)
            sl1 = np.polyfit(np.log(taus[:3]), np.log(v1[:3]), 1)[0]; sl2 = np.polyfit(np.log(taus[:3]), np.log(v2[:3]), 1)[0]
            out[nm] = dict(slope_R1=sl1, slope_R2=sl2, ratio_R1=(v1 / (s2 * taus ** 3 / 3)), ratio_R2=(v2 / (s2 * taus)))
        ax[0].axhline(1, color='k', ls='--'); ax[1].axhline(1, color='k', ls='--')
        ax[0].set_title("E|R1|^2 / (sig^2 tau^3/3)"); ax[1].set_title("E|R2|^2 / (sig^2 tau)")
        for a in ax[:2]:
            a.set_xlabel("tau"); a.legend()
        # O(h) bias of a-hat: deterministic data (sig=0), forced, x0=0, trapezoid
        p = dict(harvester.P05, sig=0.0, A=0.1, w=1.0, x0=0.0)
        a_true = L.q_true(p)[0]
        hs = np.array([4e-3, 2e-3, 1e-3, 5e-4] if quick else [4e-3, 2e-3, 1e-3, 5e-4, 2.5e-4])
        err = []
        for h in hs:
            r = sdde.simulate(p, h, 10.0, sub=1, seed=0)
            q, _ = L.laplace_fit(r, p, oracle=False, step=max(1, int(1e-2 / h)))
            err.append(q[0] - a_true)
        err = np.array(err)
        ax[2].loglog(hs, np.abs(err), 'o-', color=C['pink'], label="|a_hat - a| (sigma=0)")
        ax[2].loglog(hs, hs, 'k--', label="slope 1"); ax[2].axhline(abs(a_true), color=C['green'], label="|a| = 1.6e-5")
        ax[2].set_xlabel("h"); ax[2].legend(); ax[2].set_title("Euler O(h) bias of s^3 coefficient")
        slope_h = np.polyfit(np.log(hs), np.log(np.abs(err)), 1)[0]
    save(fig, "F3_taylor_remainders_bias")
    save_results("e03", dict(remainders=out, h=hs, a_err=err, a_true=a_true, slope_bias_h=slope_h, T=T), quick)
    print({k: (v['slope_R1'], v['slope_R2']) for k, v in out.items()}, "bias slope", slope_h, err / hs)


if __name__ == "__main__":
    a = parser(__doc__).parse_args(); main(a.quick, a.seed)
