"""E12: system B (1-DOF regenerative turning with delayed velocity damper), regime models.turning.PARAMS_B.
  x'' + 2 zeta x' + x = k_c [x(t-tau1) - x(t)] + c2 x'(t-tau2) + sig xi,   zeta = 0.05, k_c = 0.3, tau1 = 2.5, tau2 = 0.4, c2 = -0.2, sig = 0.2.
Part 1: DESPR Monte Carlo (bias, sd, sd/CR, coverage, right-mode fraction) at 3 values of T.
Part 2: baselines M1-M7 at one T (failures counted, not hidden).
Simulation only; no experimental data."""
import json
import time
from common import *
from mc_common import run_mc, print_table
import sdde
from models import turning
from estimators import despr, p05_laplace as L, km_delayfree, langevin_reg, delay_sindy_grid, ks_pseudolik, psd_delay

TERMS = ('Y', 'X')


def baselines(p, T, R, h, sub, burn, g1, g2, seed0):
    names = ['M1_P05_feasible', 'M4_ACF', 'M5_delaySINDy', 'M6_linear_pseudoLik', 'M7_PSD_cepstrum', 'DESPR']
    err = {k: [] for k in names}
    coef = {k: [] for k in ('M2_KM_delayfree', 'M3_Langevin', 'M5_delaySINDy', 'M6_linear_pseudoLik', 'DESPR')}
    sec = {}

    def tick(k, t0):
        sec[k] = sec.get(k, 0) + time.time() - t0

    for s in range(R):
        sd_ = seed0 + s
        r = sdde.simulate(p, h, T + burn, sub=sub, seed=sd_)
        n0 = int(round(burn / r['Delta']))
        X, Y = r['X'][n0:], r['Y'][n0:]
        D = r['Delta']
        t0 = time.time()
        try:
            pf = dict(p, x0=0.1, y0=0.0)
            r1 = sdde.simulate(pf, h, 60.0, sub=1, seed=sd_ + 17)
            q, info = L.laplace_fit(r1, pf, oracle=False)
            err['M1_P05_feasible'].append(info['roots'][0][0] - p['tau1'] if info['roots'] else np.nan)
        except Exception:
            err['M1_P05_feasible'].append(np.nan)
        tick('M1', t0)
        t0 = time.time(); err['M4_ACF'].append(psd_delay.acf_peak_delay(X, D, 0.2, 6.0) - p['tau1']); tick('M4', t0)
        t0 = time.time()
        d5 = delay_sindy_grid.delay_sindy_grid(X, Y, None, None, D, np.arange(0.1, 6.0, 0.05), terms=TERMS)
        err['M5_delaySINDy'].append(d5['tau'] - p['tau1']); coef['M5_delaySINDy'].append((d5['coef']['beta'], d5['coef']['k1'])); tick('M5', t0)
        t0 = time.time(); k6 = ks_pseudolik.ks_pseudolik(X, Y, D, g1, g2)
        err['M6_linear_pseudoLik'].append(k6['tau1'] - p['tau1']); tick('M6', t0)
        coef['M6_linear_pseudoLik'].append(tuple(despr.despr(X, Y, None, None, D, np.array([k6['tau1']]), np.array([k6['tau2']]),
                                                             terms=TERMS, refine=0)['coef'][k] for k in ('beta', 'k1')))
        t0 = time.time(); err['M7_PSD_cepstrum'].append(psd_delay.psd_cepstrum_delay(X, D, 0.2, 6.0) - p['tau1']); tick('M7', t0)
        t0 = time.time(); f = despr.despr(X, Y, None, None, D, g1, g2, terms=TERMS)
        err['DESPR'].append(f['tau1'] - p['tau1']); coef['DESPR'].append((f['coef']['beta'], f['coef']['k1'])); tick('DESPR', t0)
        t0 = time.time(); k2 = km_delayfree.km_delayfree(X, Y, None, None, D, terms=TERMS)['coef']; coef['M2_KM_delayfree'].append((k2['beta'], k2['k1'])); tick('M2', t0)
        t0 = time.time(); k3 = langevin_reg.langevin_reg(X, Y, D, terms=TERMS)['coef']; coef['M3_Langevin'].append((k3['beta'], k3['k1'])); tick('M3', t0)
    return {k: np.array(v, float) for k, v in err.items()}, {k: np.array(v, float) for k, v in coef.items()}, sec


if __name__ == "__main__":
    ap = parser(__doc__); ap.add_argument("--R", type=int, default=24); a = ap.parse_args()
    REPLOT = a.replot
    p = turning.PARAMS_B
    cr = json.load(open(os.path.join(RES_DIR, "e13_fisher_B.json")))['cr_sd_sqrtT_meanI']
    Ts = [500, 1000] if a.quick else [1000, 2500, 5000]
    R = 3 if a.quick else a.R
    g1 = np.arange(0.2, 6.0, 0.04); g2 = np.arange(0.04, 1.2, 0.04)
    if REPLOT:
        res = json.load(open(os.path.join(RES_DIR, "e12_turning_mc.json")))
        res['summary'] = {k: v for k, v in res['summary'].items()}
        bl = json.load(open(os.path.join(RES_DIR, "e12_baselines.json")))
        Tb, R = bl['T'], bl['R']; err = {k: np.array(v, float) for k, v in bl['tau1_errors'].items()}
        Ts = [int(k) for k in res['summary']]
    else:
        res = None
    if res is None:
        res = run_mc("e12_turning_mc" + ("_quick" if a.quick else ""), p, Ts, R, 2e-3, 10, 100.0, g1, g2, TERMS, cr, 0.3, 0.2,
                 seed0=12 * 10 ** 6, nproc=2)
    if not REPLOT:
        for T in Ts:
            print_table(res, T)
        Tb = 500 if a.quick else 2500
        err, coef, sec = baselines(p, Tb, R, 2e-3, 10, 100.0, g1, g2, 12 * 10 ** 6 + 999)
        rows = {k: dict(median_abs_err_tau1=float(np.nanmedian(np.abs(v))), rmse_tau1=float(np.sqrt(np.nanmean(v ** 2))),
                        failures=int(np.isnan(v).sum()), frac_within_0p3=float(np.mean(np.abs(v) < 0.3))) for k, v in err.items()}
        cf = {k: dict(median_rel_err_beta=float(np.median(np.abs(v[:, 0] - p['beta']) / p['beta'])),
                      median_rel_err_k1=float(np.median(np.abs(v[:, 1] - p['k1']) / p['k1']))) for k, v in coef.items()}
        out = dict(T=Tb, R=R, regime=p, tau1_errors={k: v for k, v in err.items()}, tau1_summary=rows, coef_summary=cf, seconds=sec,
                   true_beta=p['beta'], true_k1=p['k1'],
                   note="coefficient errors are relative to TRUE beta=2 zeta, k1=1+k_c; delay-free fits target beta + c1 tau1 - c2, k1 - c1 (Theorem 3)")
        save_results("e12_baselines", out, a.quick)
        print(json.dumps(rows, indent=1)); print(json.dumps(cf, indent=1))
    # figure: tau1 error boxplot + DESPR error vs T
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    names = list(err)
    ax[0].boxplot([np.abs(err[k][~np.isnan(err[k])]) if (~np.isnan(err[k])).any() else [np.nan] for k in names],
                  tick_labels=[f"{n.split('_')[0]}\n(fail {int(np.isnan(err[n]).sum())})" for n in names], patch_artist=True,
                  boxprops=dict(facecolor=C['yellow']), medianprops=dict(color='k'))
    ax[0].set_yscale("log"); ax[0].set_ylim(1e-3, 10); ax[0].set_ylabel("|tau1_hat - tau1|"); ax[0].set_title(f"system B: tau1 error, T={Tb}, {R} seeds")
    Tv = np.array(Ts, float)
    rm = [res['summary'][str(T)]['table'].get('in_mode', res['summary'][str(T)]['table'].get('all'))['tau1']['rmse'] for T in Ts]
    ax[1].loglog(Tv, rm, 'o-', color=C['blue'], label="DESPR RMSE (right-mode seeds)")
    ax[1].loglog(Tv, cr['tau1'] / np.sqrt(Tv), 'k--', label="Cramer-Rao (Fisher, 12 paths)")
    ax[1].set_xlabel("T"); ax[1].set_ylabel("tau1 error"); ax[1].legend(); ax[1].set_title("system B: DESPR vs T")
    save(fig, "F9b_turning_mc")
