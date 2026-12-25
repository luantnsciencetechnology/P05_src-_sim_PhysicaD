"""F8: comparison M1-M7 and DESPR on regime A2 (harvester, double well, V, I).
Estimators of tau1: M1 P05 Laplace (feasible; gains assumed known; short segment), M4 ACF peak, M5 delay-SINDy (shared tau),
M6 linearised Euler pseudo-likelihood, M7 PSD cepstrum, DESPR.  Coefficient bias of beta, k1: M2 delay-free KM, M3 Langevin
regression (simplified), M5, M6, DESPR.  Failures (no root / NaN) are counted, not hidden."""
from common import *
import time
import sdde
from models import harvester
from estimators import despr, p05_laplace as L, km_delayfree, langevin_reg, delay_sindy_grid, ks_pseudolik, psd_delay


def main(quick, seed=0, replot=False):
    p = harvester.INFO_A2
    T = 300.0 if quick else 2000.0
    R = 3 if quick else 10
    T_laplace = 10.0 if quick else 30.0
    g1 = np.arange(0.2, 1.8, 0.04); g2 = np.arange(0.04, 0.9, 0.04)
    rows = {k: [] for k in ('M1_P05_feasible', 'M4_ACF', 'M5_delaySINDy', 'M6_linear_pseudoLik', 'M7_PSD_cepstrum', 'DESPR')}
    coef = {k: [] for k in ('M2_KM_delayfree', 'M3_Langevin', 'M5_delaySINDy', 'M6_linear_pseudoLik', 'DESPR')}
    tm = {}
    def tick(k, t0):
        tm[k] = tm.get(k, 0) + time.time() - t0
    if not replot:
        with Timer():
            for s in range(R):
                sd_ = seed * 1000 + s
                r = sdde.simulate(p, 1e-3, T, sub=5, seed=sd_); X, Y, V, I, D = r['X'], r['Y'], r['V'], r['I'], r['Delta']
                # M1 on a short fine-step segment (Laplace needs t from 0 and trapezoid on h)
                t0 = time.time(); pf = dict(p, A=0.0, x0=0.5)
                r1 = sdde.simulate(pf, 1e-3, T_laplace, sub=1, seed=sd_ + 17)
                q, info = L.laplace_fit(r1, pf, oracle=False)
                rows['M1_P05_feasible'].append(info['roots'][0][0] - p['tau1'] if info['roots'] else np.nan); tick('M1', t0)
                t0 = time.time(); rows['M4_ACF'].append(psd_delay.acf_peak_delay(X, D, 0.2, 1.6) - p['tau1']); tick('M4', t0)
                t0 = time.time(); d5 = delay_sindy_grid.delay_sindy_grid(X, Y, V, I, D, np.arange(0.1, 1.6, 0.05))
                rows['M5_delaySINDy'].append(d5['tau'] - p['tau1']); coef['M5_delaySINDy'].append((d5['coef']['beta'], d5['coef']['k1'])); tick('M5', t0)
                t0 = time.time(); k6 = ks_pseudolik.ks_pseudolik(X, Y, D, g1, g2)
                rows['M6_linear_pseudoLik'].append(k6['tau1'] - p['tau1']); tick('M6', t0)
                f6 = despr.despr(X, Y, None, None, D, np.array([k6['tau1']]), np.array([k6['tau2']]), terms=('Y', 'X'), refine=0)
                coef['M6_linear_pseudoLik'].append((f6['coef']['beta'], f6['coef']['k1']))
                t0 = time.time(); rows['M7_PSD_cepstrum'].append(psd_delay.psd_cepstrum_delay(X, D, 0.2, 1.6) - p['tau1']); tick('M7', t0)
                t0 = time.time(); f = despr.despr(X, Y, V, I, D, g1, g2)
                rows['DESPR'].append(f['tau1'] - p['tau1']); coef['DESPR'].append((f['coef']['beta'], f['coef']['k1'])); tick('DESPR', t0)
                t0 = time.time(); k2 = km_delayfree.km_delayfree(X, Y, V, I, D)['coef']; coef['M2_KM_delayfree'].append((k2['beta'], k2['k1'])); tick('M2', t0)
                t0 = time.time(); k3 = langevin_reg.langevin_reg(X, Y, D)['coef']; coef['M3_Langevin'].append((k3['beta'], k3['k1'])); tick('M3', t0)
    if replot:
        d = json.load(open(os.path.join(RES_DIR, 'e08.json'))); T = d['T']; R = d['R']
        rows = {k: list(v) for k, v in d['tau1_abs_err'].items()}   # stored as |error|
        cn = list(d['coef_rel_err_beta']); rb = [np.array(d['coef_rel_err_beta'][k]) for k in cn]; rk = [np.array(d['coef_rel_err_k1'][k]) for k in cn]
        coef = None
    eff = km_delayfree.effective_params(p)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    names = list(rows)
    data = [np.abs(np.array(rows[k], float)) for k in names]
    fails = [int(np.isnan(d).sum()) for d in data]
    ax[0].boxplot([d[~np.isnan(d)] if (~np.isnan(d)).any() else [np.nan] for d in data], tick_labels=[f"{n.split('_')[0]}\n(fail {f})" for n, f in zip(names, fails)],
                  patch_artist=True, boxprops=dict(facecolor=C['yellow']), medianprops=dict(color='k'))
    ax[0].axhline(p['tau1'], color=C['pink'], ls='--', label="tau1 (trivial guess scale)"); ax[0].set_ylabel("|tau1_hat - tau1|"); ax[0].legend()
    ax[0].set_title(f"tau1 error, T={T}, {R} seeds"); ax[0].set_yscale("log")
    if not replot:
        cn = list(coef)
        rb = [np.abs(np.array([c[0] for c in coef[k]]) - p['beta']) / p['beta'] for k in cn]
        rk = [np.abs(np.array([c[1] for c in coef[k]]) - p['k1']) / p['k1'] for k in cn]
    x = np.arange(len(cn))
    ax[1].bar(x - 0.2, [np.median(v) for v in rb], 0.4, color=C['blue'], label="beta"); ax[1].bar(x + 0.2, [np.median(v) for v in rk], 0.4, color=C['orange'], label="k1")
    ax[1].set_xticks(x); ax[1].set_xticklabels([k.split('_')[0] for k in cn]); ax[1].set_yscale("log"); ax[1].legend()
    ax[1].set_title("median relative error of (beta, k1) vs TRUE values")
    save(fig, "F8_method_comparison")
    if replot:
        return
    save_results("e08", dict(T=T, R=R, T_laplace=T_laplace, tau1_abs_err={k: np.abs(np.array(rows[k], float)) for k in rows},
                             tau1_failures=dict(zip(names, fails)),
                             coef_rel_err_beta={k: v for k, v in zip(cn, rb)}, coef_rel_err_k1={k: v for k, v in zip(cn, rk)},
                             first_order_effective=eff, seconds=tm), quick)
    print({k: float(np.nanmedian(np.abs(v))) for k, v in rows.items()}, fails, tm)


if __name__ == "__main__":
    a = parser(__doc__).parse_args(); main(a.quick, a.seed, a.replot)
