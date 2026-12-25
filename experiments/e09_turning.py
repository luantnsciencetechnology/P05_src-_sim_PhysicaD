"""F9: regenerative turning with delayed damper (SIMULATION; no experimental data). DESPR profile of tau1 over a wide range
(multiple local minima possible), PSD of the response, estimates over seeds.  Real turning data (Mendeley, one delay) is optional:
see data/download_turning.py; it is not used here."""
from common import *
import sdde
from models import turning
from estimators import despr
from scipy.signal import welch


def main(quick, seed=0):
    p = turning.params(kc=0.3, tau1=3.0, tau2=0.3, c2=-0.3, sig=0.1, zeta=0.1)
    T = 300.0 if quick else 2000.0
    R = 3 if quick else 10
    g1 = np.arange(0.2, 8.0, 0.04 if quick else 0.02); g2 = np.arange(0.05, 1.0, 0.05)
    est = []
    with Timer():
        for s in range(R):
            r = sdde.simulate(p, 2e-3, T, sub=5, seed=seed * 1000 + s)
            f = despr.despr(r['X'], r['Y'], None, None, r['Delta'], g1, g2, terms=('Y', 'X'))
            est.append((f['tau1'], f['tau2'], f['coef']['c1'], f['coef']['c2']))
            if s == 0:
                r0, f0 = r, f
    est = np.array(est)
    D = r0['Delta']
    dev = (f0['profile'] - np.nanmin(f0['profile'])) * D / f0['sigma2_res']
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    ax[0].plot(g1, dev.min(1), color=C['blue']); ax[0].axvline(p['tau1'], color='k', ls='--', label="true tau1")
    ax[0].set_yscale('symlog', linthresh=10); ax[0].set_xlabel("tau1"); ax[0].set_ylabel("profile deviance"); ax[0].legend()
    ax[0].set_title("turning: tau1 profile (global search)")
    f_, S = welch(r0['X'] - r0['X'].mean(), fs=1 / D, nperseg=2 ** 12)
    ax[1].semilogy(f_[f_ < 1.0], S[f_ < 1.0], color=C['orange']); ax[1].set_xlabel("frequency"); ax[1].set_title("PSD of x")
    ax[2].plot(est[:, 0], est[:, 1], 'o', color=C['green']); ax[2].plot([p['tau1']], [p['tau2']], '*', ms=14, color=C['pink'], mec='k')
    ax[2].set_xlabel("tau1_hat"); ax[2].set_ylabel("tau2_hat"); ax[2].set_title(f"{R} seeds")
    save(fig, "F9_turning_simulation")
    save_results("e09", dict(T=T, R=R, true=dict(tau1=p['tau1'], tau2=p['tau2'], c1=p['c1'], c2=p['c2']), estimates_tau1_tau2_c1_c2=est,
                             median_abs_err_tau1=float(np.median(np.abs(est[:, 0] - p['tau1']))),
                             median_abs_err_tau2=float(np.median(np.abs(est[:, 1] - p['tau2']))),
                             note="simulation only"), quick)
    print(est.round(3))


if __name__ == "__main__":
    a = parser(__doc__).parse_args(); main(a.quick, a.seed)
