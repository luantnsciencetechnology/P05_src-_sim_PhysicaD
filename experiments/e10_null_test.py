"""F10: null test (no delay): the sup-over-tau deviance Lambda = max_tau [RSS0 - RSS(tau)] Delta / sigma^2 for H0: c1 = 0
is calibrated by Monte Carlo on delay-free simulations (stand-in for Silverbox / UPNA harvester; those real data are NOT used
here: see data/download_silverbox.py).  Power against a delayed alternative is reported with the null-calibrated threshold."""
from common import *
import sdde
from models import harvester
from estimators import despr


def lam_stat(X, Y, D, g1):
    """Lambda = max_tau [RSS0 - RSS(tau)] Delta / sigma2_hat, on the SAME rows (first ceil(tau_max/Delta) samples dropped for RSS0)."""
    rss, N = despr.profile_grid(X, Y, None, None, D, g1, None, terms=('Y', 'X'))
    sh = int(np.ceil(g1.max() / D))
    rss0, N0 = despr.profile_grid(X[sh:], Y[sh:], None, None, D, None, None, terms=('Y', 'X'))
    assert N0 == N, (N0, N)
    s2 = rss0[0, 0] * D / N
    dev = (rss0[0, 0] - rss[:, 0]) * D / s2
    return float(np.nanmax(dev)), g1[np.nanargmax(dev)], dev


def main(quick, seed=0):
    T = 200.0 if quick else 1500.0
    R = 12 if quick else 100
    g1 = np.arange(0.2, 2.0, 0.05)
    null = dict(beta=0.4, k1=2.0, k3=0.0, c1=0.0, c2=0.0, sig=1.0, x0=0, y0=0)
    alt = dict(null, k1=2.0, c1=0.5, tau1=1.0)
    Ln, La, prof_n, prof_a = [], [], None, None
    with Timer():
        for s in range(R):
            r = sdde.simulate(null, 1e-3, T, sub=10, seed=seed * 1000 + s)
            l, _, pr = lam_stat(r['X'], r['Y'], r['Delta'], g1); Ln.append(l); prof_n = pr if prof_n is None else prof_n
            r = sdde.simulate(alt, 1e-3, T, sub=10, seed=seed * 1000 + 500 + s)
            l, tau_hat, pr = lam_stat(r['X'], r['Y'], r['Delta'], g1); La.append(l); prof_a = pr if prof_a is None else prof_a
    Ln, La = np.array(Ln), np.array(La)
    thr = float(np.quantile(Ln, 0.95))
    power = float(np.mean(La > thr))
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    ax[0].plot(g1, prof_n, color=C['blue'], label="null"); ax[0].plot(g1, prof_a, color=C['orange'], label="alternative c1=0.5, tau1=1")
    ax[0].set_xlabel("tau1"); ax[0].set_ylabel("deviance vs no-delay"); ax[0].legend(); ax[0].set_title("profile (one seed)")
    ax[1].hist(Ln, bins=12, color=C['green'], label="null"); ax[1].hist(La, bins=12, color=C['pink'], label="alternative")
    ax[1].axvline(thr, color='k', ls='--', label="95% null quantile"); ax[1].legend(); ax[1].set_xlabel("Lambda"); ax[1].set_title("sup-deviance")
    ax[2].plot(np.sort(Ln), np.linspace(0, 1, len(Ln)), color=C['green'], label="null"); ax[2].plot(np.sort(La), np.linspace(0, 1, len(La)), color=C['pink'], label="alternative")
    ax[2].set_xlabel("Lambda"); ax[2].set_title("empirical CDF"); ax[2].legend()
    save(fig, "F10_null_test")
    save_results("e10", dict(T=T, R=R, threshold95_null=thr, power_at_threshold=power, Lambda_null=Ln, Lambda_alt=La,
                             note="simulated stand-in; the null threshold is estimated from R replications (coarse in --quick)"), quick)
    print("thr", thr, "power", power)


if __name__ == "__main__":
    a = parser(__doc__).parse_args(); main(a.quick, a.seed)
