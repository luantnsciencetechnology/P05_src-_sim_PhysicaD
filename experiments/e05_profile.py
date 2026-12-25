"""F5: profile deviance of tau1 (smooth, parabolic) and tau2 (sharp cusp, non-regular) from DESPR."""
from common import *
import sdde
from models import harvester
from estimators import despr


def main(quick, seed=0):
    T = 300.0 if quick else 3000.0
    p = harvester.INFO_A2
    g1 = np.arange(0.2, 1.8, 0.04 if quick else 0.02); g2 = np.arange(0.04, 0.9, 0.04 if quick else 0.02)
    with Timer():
        r = sdde.simulate(p, 1e-3, T, sub=5, seed=seed + 3)
        D = r['Delta']
        f = despr.despr(r['X'], r['Y'], r['V'], r['I'], D, g1, g2)
    rss = f['profile']; s2 = f['sigma2_res']
    dev = (rss - np.nanmin(rss)) * D / s2
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    ax[0].plot(g1, dev.min(1), color=C['blue']); ax[0].axvline(p['tau1'], color='k', ls='--', label="true")
    ax[0].axvline(f['tau1'], color=C['orange'], label="DESPR"); ax[0].axhline(3.84, color=C['pink'], ls=':', label="95% LR")
    ax[0].set_xlabel("tau1"); ax[0].set_ylabel("profile deviance"); ax[0].set_title("tau1: smooth"); ax[0].legend()
    ax[1].plot(g2, dev.min(0), color=C['green']); ax[1].axvline(p['tau2'], color='k', ls='--')
    ax[1].axvline(f['tau2'], color=C['orange']); ax[1].axhline(3.84, color=C['pink'], ls=':')
    ax[1].set_xlabel("tau2"); ax[1].set_title("tau2: cusp (rate 1/T)")
    # fine zoom around tau2 at fixed tau1-hat: V-shaped (Brownian-type) profile
    fine = np.linspace(max(f['tau2'] - 0.06, 0.02), f['tau2'] + 0.06, 49)
    rss_f, _ = despr.profile_grid(r['X'], r['Y'], r['V'], r['I'], D, np.array([f['tau1']]), fine)
    dev_f = (rss_f[0] - rss_f.min()) * D / s2
    ax[2].plot(fine, dev_f, 'o-', color=C['violet'], ms=3); ax[2].axvline(p['tau2'], color='k', ls='--')
    ax[2].set_xlabel("tau2 (zoom, tau1 = tau1-hat)"); ax[2].set_title("zoom: kink at the optimum")
    save(fig, "F5_profiles_tau1_tau2")
    save_results("e05", dict(T=T, true=dict(tau1=p['tau1'], tau2=p['tau2']), tau1_hat=f['tau1'], tau2_hat=f['tau2'],
                             ci_tau1=f['ci_tau1'], coef=f['coef'], sigma2_res=s2), quick)
    print(f['tau1'], f['tau2'], f['ci_tau1'])


if __name__ == "__main__":
    a = parser(__doc__).parse_args(); main(a.quick, a.seed)
