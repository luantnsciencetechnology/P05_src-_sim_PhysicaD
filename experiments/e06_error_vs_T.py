"""F6: DESPR error of (tau1, tau2) versus observation length T (log-log) with Cramer-Rao line for tau1
(all regular parameters unknown) and the 1/T scale for tau2.  Only what is computed is reported."""
from common import *
import json
import sdde
from models import harvester
from estimators import despr
from theory import fisher as F


def main(quick, seed=0, replot=False):
    p = harvester.INFO_A2
    Ts = [100, 200, 400] if quick else [250, 500, 1000, 2000, 4000]
    R = 3 if quick else 20
    g1 = np.arange(0.2, 1.8, 0.04); g2 = np.arange(0.04, 0.9, 0.04)
    unk = ['beta', 'k1', 'k3', 'k5', 'kap', 'th', 'c1', 'c2', 'tau1']
    if replot:
        d = json.load(open(os.path.join(RES_DIR, 'e06.json'))); Ts = d['Ts']; Tv = np.array(Ts, float)
        rm1 = np.array(d['rmse_tau1']); rm2 = np.array(d['rmse_tau2']); cr = d['cr_sd_tau1'][0] * np.sqrt(Ts[0]); cov = d['ci95_coverage_tau1']; R = d['R']
    else:
        err1, err2, cov = {}, {}, {}
        with Timer():
            I, _ = F.fisher_gram(p, unk, T=5e3 if quick else 2e4, h=5e-4, sub=10, seed=5)
            cr = F.cr_sd(I, 1.0)[-1]                           # sd(tau1) * sqrt(T)
            for T in Ts:
                e1, e2, cv = [], [], 0
                for s in range(R):
                    r = sdde.simulate(p, 1e-3, T, sub=5, seed=seed * 10 ** 5 + 100 * int(T) + s)
                    f = despr.despr(r['X'], r['Y'], r['V'], r['I'], r['Delta'], g1, g2)
                    e1.append(f['tau1'] - p['tau1']); e2.append(f['tau2'] - p['tau2'])
                    cv += int(f['ci_tau1'] is not None and f['ci_tau1'][0] <= p['tau1'] <= f['ci_tau1'][1])
                err1[T], err2[T], cov[T] = np.array(e1), np.array(e2), cv / R
                print(T, "rmse tau1", np.sqrt(np.mean(err1[T] ** 2)), "CR", cr / np.sqrt(T), "rmse tau2", np.sqrt(np.mean(err2[T] ** 2)))
        Tv = np.array(Ts, float)
        rm1 = np.array([np.sqrt(np.mean(err1[T] ** 2)) for T in Ts]); rm2 = np.array([np.sqrt(np.mean(err2[T] ** 2)) for T in Ts])
    m = Tv >= 1000  # smaller T contain wrong-mode (global-search) failures; slope is fitted for T >= 1000
    s1 = np.polyfit(np.log(Tv[m]), np.log(rm1[m]), 1)[0]; s2 = np.polyfit(np.log(Tv[m]), np.log(rm2[m]), 1)[0]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].loglog(Tv, rm1, 'o-', color=C['blue'], label=f"DESPR RMSE (slope {s1:.2f}, T>=1000)")
    ax[0].loglog(Tv, cr / np.sqrt(Tv), 'k--', label="Cramer-Rao (all regular params unknown)")
    ax[0].loglog(Tv, F.sd_tau1_rule(Tv, p['c1'], p['tau1'], p['tau2'], gains_known=False), color=C['pink'], ls=':',
                 label="rule 1/sqrt(T c1^2 tau1 psi(r))")
    ax[0].set_xlabel("T"); ax[0].set_ylabel("tau1 error"); ax[0].legend(fontsize=7); ax[0].set_title("tau1 (regular, sqrt(T))")
    ax[1].loglog(Tv, rm2, 's-', color=C['orange'], label=f"DESPR RMSE (slope {s2:.2f}, T>=1000)")
    ax[1].loglog(Tv, F.rmse_tau2_scale(Tv, p['c2']), 'k--', label="sqrt(26)/(c2^2 T)  [S], 1-param Gaussian")
    ax[1].set_xlabel("T"); ax[1].legend(fontsize=7); ax[1].set_title("tau2 (non-regular, 1/T)")
    save(fig, "F6_error_vs_T")
    if not replot:
        save_results("e06", dict(Ts=Ts, R=R, rmse_tau1=rm1, rmse_tau2=rm2, slope_tau1=s1, slope_tau2=s2,
                             cr_sd_tau1=[cr / np.sqrt(T) for T in Ts], ci95_coverage_tau1=cov,
                             note="grid step 0.04 + zoom refinement; CR from Gram time averages; R seeds per T"), quick)


if __name__ == "__main__":
    a = parser(__doc__).parse_args(); main(a.quick, a.seed, a.replot)
