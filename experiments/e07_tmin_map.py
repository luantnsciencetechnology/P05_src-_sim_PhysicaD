"""F7: design map T_min(c1, tau1) for sd(tau1_hat) <= eps, with numerical Fisher checks of the closed-form rule."""
from common import *
import sdde
from models import harvester
from theory import fisher as F


def main(quick, seed=0):
    eps = 0.05
    c1 = np.logspace(-1.3, 0, 60); t1 = np.logspace(-1.3, 0.3, 60)
    Cc, Tt = np.meshgrid(c1, t1, indexing='ij')
    Tmin_known = F.t_min(Cc, Tt, eps, True)
    Tmin_all = F.t_min(Cc, Tt, eps, False, tau2=0.1 * Tt)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a, M, ttl in zip(ax, (Tmin_known, Tmin_all), ("gains c1,c2 known", "all gains unknown, tau2 = 0.1 tau1")):
        im = a.pcolormesh(c1, t1, np.log10(M).T, shading='auto', cmap='turbo')
        cs = a.contour(c1, t1, np.log10(M).T, levels=[2, 3, 4, 5, 6], colors='k', linewidths=0.8)
        a.clabel(cs, fmt=lambda v: f"1e{int(v)}", fontsize=7)
        a.set_xscale('log'); a.set_yscale('log'); a.set_xlabel("c1"); a.set_ylabel("tau1"); a.set_title(f"log10 T_min, eps={eps}: {ttl}")
        a.plot([0.1], [0.1], '*', color='white', ms=12, mec='k'); fig.colorbar(im, ax=a)
    # numerical check of the rule (small-tau regime) with the Gram-based Fisher matrix
    pts = [(0.3, 0.2), (0.4, 0.1)] if quick else [(0.3, 0.2), (0.4, 0.1), (0.6, 0.2), (0.2, 0.3)]
    chk = []
    with Timer():
        for (c, t) in pts:
            p = dict(harvester.P05, c1=c, tau1=t, c2=0.0, tau2=0.01, sig=1.0)
            I, _ = F.fisher_gram(p, ['beta', 'k1', 'k3', 'k5', 'kap', 'th', 'tau1'], T=3e3 if quick else 1e4, h=5e-4, sub=10, seed=3)
            chk.append((c, t, float(F.cr_sd(I, 1.0)[-1]), float(F.sd_tau1_rule(1.0, c, t))))
            ax[0].plot([c], [t], 'o', color='white', mec='k')
    save(fig, "F7_Tmin_map")
    save_results("e07", dict(eps=eps, check_c1_tau1_numCRsd_ruleSd_at_T1=chk,
                             P05_claim_T_needed=F.t_min(0.1, 0.1, 0.002, True),
                             note="P05 star at (0.1,0.1); eps=0.002 would need T=2.5e8 (gains known)"), quick)
    print(chk, F.t_min(0.1, 0.1, 0.002, True))


if __name__ == "__main__":
    a = parser(__doc__).parse_args(); main(a.quick, a.seed)
